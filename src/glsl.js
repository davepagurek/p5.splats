// These are added after the start of p5's own shaders: the version, precision
// and the IN and OUT macros
export const vert = `precision highp int;
#define HOOK_DEFINES

// Loosely following https://github.com/antimatter15/splat (MIT)

IN vec3 aPosition;

uniform sampler2D uSplatData;
uniform vec3 uSplatCenter;
uniform int uSplatTexels;
uniform int uSHDegree;
uniform mat4 uModelMatrix;
uniform mat4 uViewMatrix;
uniform mat4 uProjectionMatrix;
uniform vec4 uViewport;

struct SplatVertex {
  vec3 position;
  vec3 scale;
  vec3 color;
  float opacity;
};

OUT vec2 vSplatCoord;
OUT vec3 vSplatColor;
OUT float vSplatOpacity;

// Each splat takes four consecutive texels, so that its data can be found from
// gl_InstanceID. Rows are as wide as the texture. The alpha channel is always 1
// and holds no data, because p5 premultiplies uploads by alpha.
//   0: position relative to the chunk center (xyz)
//   1: scale (xyz)
//   2: rotation (xyz)
//   3: rotation w, opacity, color packed as r * 65536 + g * 256 + b (bytes)
// A float holds integers up to 2^24 exactly, so the three color bytes fit in one.
// If the splats have spherical harmonics, each coefficient takes one more texel,
// as the rgb of its three channels.
vec4 splatTexel(int i) {
  int width = textureSize(uSplatData, 0).x;
  return texelFetch(uSplatData, ivec2(i % width, i / width), 0);
}

// The constants of the spherical harmonic basis functions, from
// https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/sh_utils.py
const float SH_C1 = 0.4886025119029199;
const float SH_C2[5] = float[5](1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396);
const float SH_C3[7] = float[7](-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435);

void main() {
  int base = gl_InstanceID * uSplatTexels;
  vec4 d0 = splatTexel(base);
  vec4 d1 = splatTexel(base + 1);
  vec4 d2 = splatTexel(base + 2);
  vec4 d3 = splatTexel(base + 3);

  float packedColor = d3.z;
  vec3 color = vec3(
    floor(packedColor / 65536.0),
    floor(mod(packedColor, 65536.0) / 256.0),
    mod(packedColor, 256.0)
  ) / 255.0;

  // View dependent color, from the direction the camera sees the splat from. The
  // spherical harmonic coefficients are in the file's space, so the camera
  // position needs to be in object space too. The chunk center is already in the
  // model matrix, so this works with the positions relative to the chunk.
  if (uSHDegree > 0) {
    mat4 modelView = uViewMatrix * uModelMatrix;
    vec3 cameraLocal = -(inverse(mat3(modelView)) * modelView[3].xyz);
    vec3 dir = normalize(d0.xyz - cameraLocal);
    float x = dir.x, y = dir.y, z = dir.z;
    int sh = base + 4;
    color += -SH_C1 * y * splatTexel(sh).rgb + SH_C1 * z * splatTexel(sh + 1).rgb - SH_C1 * x * splatTexel(sh + 2).rgb;
    if (uSHDegree > 1) {
      float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
      color += SH_C2[0] * xy * splatTexel(sh + 3).rgb
        + SH_C2[1] * yz * splatTexel(sh + 4).rgb
        + SH_C2[2] * (2.0 * zz - xx - yy) * splatTexel(sh + 5).rgb
        + SH_C2[3] * xz * splatTexel(sh + 6).rgb
        + SH_C2[4] * (xx - yy) * splatTexel(sh + 7).rgb;
      if (uSHDegree > 2) {
        color += SH_C3[0] * y * (3.0 * xx - yy) * splatTexel(sh + 8).rgb
          + SH_C3[1] * xy * z * splatTexel(sh + 9).rgb
          + SH_C3[2] * y * (4.0 * zz - xx - yy) * splatTexel(sh + 10).rgb
          + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * splatTexel(sh + 11).rgb
          + SH_C3[4] * x * (4.0 * zz - xx - yy) * splatTexel(sh + 12).rgb
          + SH_C3[5] * z * (xx - yy) * splatTexel(sh + 13).rgb
          + SH_C3[6] * x * (xx - 3.0 * yy) * splatTexel(sh + 14).rgb;
      }
    }
    color = clamp(color, 0.0, 1.0);
  }

  SplatVertex splat;
  splat.position = d0.xyz + uSplatCenter;
  splat.scale = d1.xyz;
  splat.color = color;
  splat.opacity = d3.y;

  // Object space is the file's own space. The chunk's center is part of the
  // model matrix, so take it back out before applying that.
#ifdef AUGMENTED_HOOK_getObjectInputs
  splat = HOOK_getObjectInputs(splat);
#endif

  SplatVertex worldSplat = splat;
  worldSplat.position = (uModelMatrix * vec4(splat.position - uSplatCenter, 1.0)).xyz;
#ifdef AUGMENTED_HOOK_getWorldInputs
  worldSplat = HOOK_getWorldInputs(worldSplat);
#endif

  SplatVertex cameraSplat = worldSplat;
  cameraSplat.position = (uViewMatrix * vec4(worldSplat.position, 1.0)).xyz;
#ifdef AUGMENTED_HOOK_getCameraInputs
  cameraSplat = HOOK_getCameraInputs(cameraSplat);
#endif

  // Whichever hook changes the scale, it is in object space
  vec3 t = cameraSplat.position;
  vec4 clip = uProjectionMatrix * vec4(t, 1.0);

  // Build the covariance matrix for the ellipsoid gaussian (see
  // https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
  // M = R * S turns a sphere into the ellipsoid, and the covariance is M * M^T
  vec4 q = normalize(vec4(d2.xyz, d3.x));
  float x = q.x, y = q.y, z = q.z, w = q.w;
  mat3 R = mat3(
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
    2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
    2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)
  );
  mat3 M = mat3(R[0] * cameraSplat.scale.x, R[1] * cameraSplat.scale.y, R[2] * cameraSplat.scale.z);
  mat3 sigma = M * transpose(M);

  // Rotate it into camera space, then squash it to a 2x2 covariance in pixels
  // by linearizing the perspective projection (its Jacobian) at the splat center
  mat3 W = mat3(uViewMatrix * uModelMatrix);
  mat3 sigmaCam = W * sigma * transpose(W);
  float fx = uProjectionMatrix[0][0] * uViewport.z * 0.5;
  float fy = uProjectionMatrix[1][1] * uViewport.w * 0.5;
  vec3 j0 = vec3(-fx / t.z, 0.0, fx * t.x / (t.z * t.z));
  vec3 j1 = vec3(0.0, -fy / t.z, fy * t.y / (t.z * t.z));
  // The 0.3 keeps splats from getting thinner than a pixel
  float a = dot(j0, sigmaCam * j0) + 0.3;
  float b = dot(j0, sigmaCam * j1);
  float c = dot(j1, sigmaCam * j1) + 0.3;

  // Principal axes of the 2D covariance
  float mid = 0.5 * (a + c);
  float rad = sqrt(max(0.1, mid * mid - (a * c - b * b)));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.01);
  vec2 axis = abs(l1 - a) > abs(l1 - c) ? vec2(b, l1 - a) : vec2(l1 - c, b);
  axis = length(axis) < 1e-6 ? vec2(1.0, 0.0) : normalize(axis);
  vec2 major = min(sqrt(2.0 * l1), 1024.0) * axis;
  vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(axis.y, -axis.x);

  // The quad is -0.5 to 0.5, and covers two standard deviations out
  vec2 corner = aPosition.xy * 4.0;
  vec2 offsetPixels = corner.x * major + corner.y * minor;
  gl_Position = vec4(clip.xy + offsetPixels * 2.0 / uViewport.zw * clip.w, clip.zw);

  vSplatCoord = corner;
  vSplatColor = cameraSplat.color;
  vSplatOpacity = cameraSplat.opacity;
}
`

export const frag = `precision highp int;
#define HOOK_DEFINES

struct SplatColor {
  vec3 color;
  float alpha;
  vec2 coord;
};

IN vec2 vSplatCoord;
IN vec3 vSplatColor;
IN float vSplatOpacity;

float random(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  float r2 = dot(vSplatCoord, vSplatCoord);
  if (r2 > 4.0) discard;

  SplatColor splat;
  splat.color = vSplatColor;
  splat.alpha = vSplatOpacity * exp(-r2);
  splat.coord = vSplatCoord;
#ifdef AUGMENTED_HOOK_getSplatColor
  splat = HOOK_getSplatColor(splat);
#endif

#ifdef AUGMENTED_HOOK_getFinalSplatColor
  // Hooks work with unmultiplied alpha, like the rest of p5
  OUT_COLOR = HOOK_getFinalSplatColor(splat);
  OUT_COLOR.rgb *= OUT_COLOR.a;
#else
  // Stochastic transparency: keep a fragment with a probability equal to its
  // alpha, and draw it fully opaque. Splats in a chunk don't need sorting that
  // way, because they depth test like opaque geometry.
  if (splat.alpha < 0.01 || pow(random(gl_FragCoord.xy + splat.alpha * 100.0), 1.5) > splat.alpha) discard;
  // if ((random(gl_FragCoord.xy)) > (alpha)) discard;
  OUT_COLOR = vec4(splat.color, 1.0);
#endif
}
`

// Hook points, in the format p5.Shader takes. The vertex hooks are for the
// position and size of each splat, and the fragment hook is for its final color
// and alpha, and the final color. The final color is used instead of the
// stochastic test when it is set.
export const hooks = {
  vertex: {
    'SplatVertex getObjectInputs': '(SplatVertex splat) { return splat; }',
    'SplatVertex getWorldInputs': '(SplatVertex splat) { return splat; }',
    'SplatVertex getCameraInputs': '(SplatVertex splat) { return splat; }',
  },
  fragment: {
    'SplatColor getSplatColor': '(SplatColor splat) { return splat; }',
    // Replaces the stochastic test, so this is the output color. This default is
    // plain alpha blending.
    'vec4 getFinalSplatColor': '(SplatColor splat) { return vec4(splat.color, splat.alpha); }',
  },
}
