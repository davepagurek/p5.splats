const SAMPLE = 'https://huggingface.co/cakewalk/splat-data/resolve/main/nike.splat'

let scene
let s // Scale that makes the scene about 400 units wide

async function setup() {
  createCanvas(windowWidth, windowHeight, WEBGL)
  scene = await loadSplat(SAMPLE, { chunkSize: 30000 })

  const { min, max } = scene.bounds
  const center = min.map((v, i) => (v + max[i]) / 2)
  s = 400 / Math.hypot(...max.map((v, i) => v - min[i]))
  camera(center[0] * s, center[1] * s - 120, center[2] * s + 400, ...center.map((v) => v * s), 0, 1, 0)
}

function draw() {
  background(8)
  orbitControl()
  if (!scene) return

  scale(s)
  splat(scene)
}
