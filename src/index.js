import quickselect from 'quickselect'
import 'p5.transparency'
import {
  readFile,
  materializeToDataTable,
  createChunkDataPool,
  MemoryReadFileSystem,
} from '@playcanvas/splat-transform'
import { vert, frag, hooks } from './glsl.js'

// Zeroth-order spherical harmonic, 1 / (2 * sqrt(pi)). From SH2RGB in
// https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/sh_utils.py
const SH_C0 = 0.28209479177387814

const sigmoid = (x) => 1 / (1 + Math.exp(-x))
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x)

const FORMATS = ['ply', 'splat', 'spz', 'sog', 'ksplat']

// Splat formats have no registered mime types, so match on whatever a server
// or File is likely to call them
const formatFromMime = (mime = '') => FORMATS.find((f) => mime.toLowerCase().includes(f))

const formatFromName = (name = '') => {
  const ext = name.split('#')[0].split('?')[0].split('.').pop().toLowerCase()
  return FORMATS.find((f) => f === ext)
}

// Returns the bytes and the best guess at the format from the source itself:
// the mime type first, then the file name
const readSource = async (source) => {
  if (typeof source === 'string') {
    const res = await fetch(source)
    if (!res.ok) throw new Error(`p5.splat could not load ${source}: ${res.status}`)
    return {
      bytes: new Uint8Array(await res.arrayBuffer()),
      format: formatFromMime(res.headers.get('content-type')) || formatFromName(source),
    }
  }
  if (source instanceof Uint8Array) return { bytes: source }
  if (source instanceof ArrayBuffer) return { bytes: new Uint8Array(source) }
  if (typeof source.arrayBuffer === 'function') {
    return {
      bytes: new Uint8Array(await source.arrayBuffer()),
      format: formatFromMime(source.type) || formatFromName(source.name),
    }
  }
  throw new Error('p5.splat can load a URL, File, ArrayBuffer or Uint8Array.')
}

// Reads any format splat-transform understands, and returns plain typed arrays
// in the units the shader wants: linear scales, normalized (x, y, z, w)
// quaternions, 0-1 colors and 0-1 opacities. Positions stay in the file's own
// coordinate frame. Spherical harmonics (view dependent color) are read up to
// `shDegree`, which is the highest there is (3) unless set lower, or the degree in
// the file if that is lower.
const parseSplats = async (source, { format, shDegree = 3 } = {}) => {
  const read = await readSource(source)
  const inputFormat = format || read.format
  if (!inputFormat) {
    throw new Error(`p5.splat could not tell what format this is. Pass { format } as one of: ${FORMATS.join(', ')}.`)
  }

  // The file name is only a key into the in-memory file system
  const name = `splat.${inputFormat}`
  const fileSystem = new MemoryReadFileSystem()
  fileSystem.set(name, read.bytes)

  const sources = await readFile({ filename: name, inputFormat, fileSystem })
  const tables = []
  try {
    for (const src of sources) {
      tables.push(await materializeToDataTable(src, createChunkDataPool()))
    }
  } finally {
    await Promise.all(sources.map((src) => src.close()))
  }

  const count = tables.reduce((sum, t) => sum + t.numRows, 0)

  // Files list the coefficients of each color channel one after the other, as
  // f_rest_0 onwards. Up to a degree there are (degree + 1)^2 - 1 coefficients per
  // channel, not counting the first one, which is the base color
  let restCount = 0
  while (tables[0]?.getColumnByName(`f_rest_${restCount}`)) restCount++
  const restPerChannel = restCount / 3
  const availableDegree = Math.floor(Math.sqrt(restPerChannel + 1)) - 1
  const degree = Math.min(shDegree, availableDegree)
  const shCoefficients = Math.pow(degree + 1, 2) - 1

  const out = {
    count,
    shDegree: degree,
    shCoefficients,
    sh: new Float32Array(count * shCoefficients * 3),
    positions: new Float32Array(count * 3),
    scales: new Float32Array(count * 3),
    rotations: new Float32Array(count * 4),
    colors: new Float32Array(count * 3),
    opacities: new Float32Array(count),
  }

  let base = 0
  for (const table of tables) {
    const getColumnData = (n) => table.getColumnByName(n)?.data
    const [x, y, z] = ['x', 'y', 'z'].map(getColumnData)
    const [s0, s1, s2] = ['scale_0', 'scale_1', 'scale_2'].map(getColumnData)
    const [qw, qx, qy, qz] = ['rot_0', 'rot_1', 'rot_2', 'rot_3'].map(getColumnData)
    const [c0, c1, c2] = ['f_dc_0', 'f_dc_1', 'f_dc_2'].map(getColumnData)
    const opacity = getColumnData('opacity')
    // Ordered by coefficient and then by channel, which is how the shader reads them
    const shColumns = []
    for (let k = 0; k < shCoefficients; k++) {
      for (let c = 0; c < 3; c++) shColumns.push(getColumnData(`f_rest_${c * restPerChannel + k}`))
    }
    if (!x || !y || !z || !s0 || !qw) {
      throw new Error(`p5.splat could not find splat columns in ${name}. Is it a Gaussian splat file?`)
    }

    for (let i = 0; i < table.numRows; i++) {
      const j = base + i
      out.positions[j * 3] = x[i]
      out.positions[j * 3 + 1] = y[i]
      out.positions[j * 3 + 2] = z[i]

      // exp values: files store log scales
      out.scales[j * 3] = Math.exp(s0[i])
      out.scales[j * 3 + 1] = Math.exp(s1[i])
      out.scales[j * 3 + 2] = Math.exp(s2[i])

      // Each splat's rotation is a unit quaternion. Files store it as (w, x, y, z), but
      // we store (x, y, z, w) to make shader swizzles less confusing
      const norm = Math.hypot(qw[i], qx[i], qy[i], qz[i]) || 1
      out.rotations[j * 4] = qx[i] / norm
      out.rotations[j * 4 + 1] = qy[i] / norm
      out.rotations[j * 4 + 2] = qz[i] / norm
      out.rotations[j * 4 + 3] = qw[i] / norm

      out.colors[j * 3] = clamp01(0.5 + SH_C0 * (c0 ? c0[i] : 0))
      out.colors[j * 3 + 1] = clamp01(0.5 + SH_C0 * (c1 ? c1[i] : 0))
      out.colors[j * 3 + 2] = clamp01(0.5 + SH_C0 * (c2 ? c2[i] : 0))

      out.opacities[j] = opacity ? sigmoid(opacity[i]) : 1

      for (let n = 0; n < shColumns.length; n++) out.sh[j * shColumns.length + n] = shColumns[n][i]
    }
    base += table.numRows
  }

  return out
}

const boundsOf = (indices, positions, lo, hi) => {
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (let n = lo; n < hi; n++) {
    const i = indices[n] * 3
    for (let a = 0; a < 3; a++) {
      const v = positions[i + a]
      if (v < min[a]) min[a] = v
      if (v > max[a]) max[a] = v
    }
  }
  return { min, max }
}

// Builds chunks into a kd tree until chunks have at most `chunkSize` items
const buildChunks = (positions, count, chunkSize) => {
  const indices = new Uint32Array(count)
  for (let i = 0; i < count; i++) indices[i] = i

  const chunks = []
  const stack = [[0, count]] // [min, max) regions of chunks
  while (stack.length > 0) {
    const [lo, hi] = stack.pop()
    const { min, max } = boundsOf(indices, positions, lo, hi)
    if (hi - lo <= chunkSize) {
      chunks.push({
        indices: indices.subarray(lo, hi),
        count: hi - lo,
        min,
        max,
        center: [0, 1, 2].map((a) => (min[a] + max[a]) / 2),
      })
      continue
    }
    // Split on axis with the biggest spread
    const spreads = [0, 1, 2].map((a) => max[a] - min[a])
    const axis = spreads.indexOf(Math.max(...spreads))
    const mid = Math.floor((lo + hi) / 2)
    quickselect(indices, mid, lo, hi - 1, (a, b) => positions[a * 3 + axis] - positions[b * 3 + axis])
    stack.push([lo, mid], [mid, hi])
  }
  return chunks
}

const TEXTURE_WIDTH = 2048
const BASE_TEXELS_PER_SPLAT = 4 // Keep in sync with the vertex shader in glsl.js

function splat(p5, fn) {
  class Splat {
    constructor(sketch, data, chunks) {
      this.sketch = sketch
      this.data = data
      this.chunks = chunks
      this.count = data.count
      this.shDegree = data.shDegree
      this.texelsPerSplat = BASE_TEXELS_PER_SPLAT + data.shCoefficients
    }

    // Makes sure each chunk has a texture, and lets go of the CPU copy of the
    // splats once they are uploaded. This needs a canvas, so it is called when
    // drawing, but it can be called earlier to do the upload up front.
    upload() {
      if (!this.data) return
      for (const chunk of this.chunks) {
        chunk.texture = createChunkTexture(this.sketch, this.data, chunk)
        chunk.indices = null
      }
      this.data = null
    }

    get bounds() {
      const min = [Infinity, Infinity, Infinity]
      const max = [-Infinity, -Infinity, -Infinity]
      for (const chunk of this.chunks) {
        for (let a = 0; a < 3; a++) {
          min[a] = Math.min(min[a], chunk.min[a])
          max[a] = Math.max(max[a], chunk.max[a])
        }
      }
      return { min, max }
    }
  }
  p5.Splat = Splat

  // Marks a shader, and any shader made from it with modify(), so that splat()
  // can tell it apart from other shaders
  const markSplatShader = (shader) => {
    shader.isSplatShader = true
    const modify = shader.modify
    shader.modify = function(...args) {
      return markSplatShader(modify.apply(this, args))
    }
    return shader
  }

  // The start of p5's own shader source: the version, precision and the IN and
  // OUT macros that hooks sharing values between stages need. It ends after the
  // getTexture helper that closes p5's macros, and everything after that is
  // p5's own shader, which we replace.
  const preamble = (src) => {
    const helper = src.indexOf('vec4 getTexture(')
    if (helper === -1) throw new Error("p5.splat could not find the macros at the start of p5's shaders. p5's shader source may have changed.")
    return src.slice(0, src.indexOf('}', helper) + 1)
  }

  fn.baseSplatShader = function() {
    if (!this._baseSplatShader) {
      const base = this.baseColorShader()
      this._baseSplatShader = markSplatShader(
        new p5.Shader(this._renderer, preamble(base._vertSrc) + vert, preamble(base._fragSrc) + frag, hooks)
      )
    }
    return this._baseSplatShader
  }

  fn.buildSplatMaterial = function(...args) {
    return this.baseSplatShader().modify(...args)
  }

  // Packs one chunk's splats into a float framebuffer, used as a data texture
  const createChunkTexture = (sketch, data, chunk) => {
    const texelsPerSplat = BASE_TEXELS_PER_SPLAT + data.shCoefficients
    const rows = Math.ceil((chunk.count * texelsPerSplat) / TEXTURE_WIDTH)
    const texture = sketch.createFramebuffer({
      width: TEXTURE_WIDTH,
      height: rows,
      density: 1,
      format: sketch.FLOAT,
      antialias: false,
      depth: false,
      textureFiltering: sketch.NEAREST,
    })

    texture.loadPixels()
    const px = texture.pixels
    const [cx, cy, cz] = chunk.center
    for (let n = 0; n < chunk.count; n++) {
      const i = chunk.indices[n]
      const o = n * texelsPerSplat * 4
      px[o] = data.positions[i * 3] - cx
      px[o + 1] = data.positions[i * 3 + 1] - cy
      px[o + 2] = data.positions[i * 3 + 2] - cz
      px[o + 4] = data.scales[i * 3]
      px[o + 5] = data.scales[i * 3 + 1]
      px[o + 6] = data.scales[i * 3 + 2]
      px[o + 8] = data.rotations[i * 4]
      px[o + 9] = data.rotations[i * 4 + 1]
      px[o + 10] = data.rotations[i * 4 + 2]
      px[o + 12] = data.rotations[i * 4 + 3]
      px[o + 13] = data.opacities[i]
      const r = Math.round(data.colors[i * 3] * 255)
      const g = Math.round(data.colors[i * 3 + 1] * 255)
      const b = Math.round(data.colors[i * 3 + 2] * 255)
      px[o + 14] = r * 65536 + g * 256 + b

      // The spherical harmonic coefficients each take up a texel, after the base ones
      for (let k = 0; k < data.shCoefficients; k++) {
        for (let c = 0; c < 3; c++) {
          px[o + (BASE_TEXELS_PER_SPLAT + k) * 4 + c] = data.sh[(i * data.shCoefficients + k) * 3 + c]
        }
      }

      // Alpha needs to stay 1 because uploads use premultiplied alpha and we don't want it messing with the rgb channels
      for (let t = 0; t < texelsPerSplat; t++) px[o + t * 4 + 3] = 1
    }

    texture.updatePixels()
    // Let this get GCed to save memory; we're not gonna read it here anyway
    texture.pixels = undefined
    return texture
  }

  fn.loadSplat = async function(source, { chunkSize = 50000, format, shDegree = 3 } = {}) {
    const data = await parseSplats(source, { format, shDegree })
    return new Splat(this, data, buildChunks(data.positions, data.count, chunkSize))
  }

  // Chunks are drawn with drawTransparent from p5.transparency, which orders
  // them back to front by the position of each chunk's center
  fn.splat = function(scene) {
    scene.upload()
    const current = this._renderer.states.userFillShader
    const shader = current?.isSplatShader ? current : this.baseSplatShader()
    for (const chunk of scene.chunks) {
      this.push()
      this.translate(...chunk.center)
      this.drawTransparent(() => {
        this.shader(shader)
        this.noStroke()
        shader.setUniform('uSplatData', chunk.texture)
        shader.setUniform('uSplatCenter', chunk.center)
        shader.setUniform('uSplatTexels', scene.texelsPerSplat)
        shader.setUniform('uSHDegree', scene.shDegree)
        this.instances(chunk.count).plane(1, 1)
      })
      this.pop()
    }
  }
}

if (typeof p5 !== 'undefined') {
  p5.registerAddon(splat)
}
