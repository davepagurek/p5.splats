// A large .ply (263 MB) with view dependent colors
// const SAMPLE = 'https://huggingface.co/cakewalk/splat-data/resolve/main/gs_FF3_lumix_4k%203.ply'

// A nike shoe, as a small .splat with no view dependent colors
const SAMPLE = 'https://huggingface.co/cakewalk/splat-data/resolve/main/nike.splat'

// true: stochastic transparency, with big chunks
// false: alpha blending with much smaller chunks that are sorted
const STOCHASTIC = true

let scene
let material
let s // Scale that makes the scene about 400 units wide

async function setup() {
  createCanvas(windowWidth, windowHeight, WEBGL)
  scene = await loadSplat(SAMPLE, { chunkSize: STOCHASTIC ? 30000 : 500 })

  material = buildSplatMaterial(() => {
    worldInputs.begin()
    worldInputs.position.y += sin(worldInputs.position.x * 0.05 + millis() * 0.002) * 5
    worldInputs.end()
  })

  if (!STOCHASTIC) {
    material = material.modify(() => {
      finalSplatColor.begin()
      finalSplatColor.set([finalSplatColor.color, finalSplatColor.alpha])
      finalSplatColor.end()
    })
  }

  const { min, max } = scene.bounds
  const center = min.map((v, i) => (v + max[i]) / 2)
  s = 400 / Math.hypot(...max.map((v, i) => v - min[i]))
  camera(center[0] * s, center[1] * s - 120, center[2] * s + 400, ...center.map((v) => v * s), 0, 1, 0)
}

function draw() {
  background(8)
  orbitControl()
  if (!scene) return

  if (!STOCHASTIC) p5.instance.drawingContext.disable(p5.instance.drawingContext.DEPTH_TEST)
  scale(s) // * 250
  shader(material)
  if (!STOCHASTIC) p5.instance.drawingContext.enable(p5.instance.drawingContext.DEPTH_TEST)
  splat(scene)
}
