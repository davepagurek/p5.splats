const SAMPLE = 'https://huggingface.co/cakewalk/splat-data/resolve/main/nike.splat'

let scene
let s // Scale that makes the scene about 400 units wide, which is what p5's strokes expect

async function setup() {
  createCanvas(windowWidth, windowHeight, WEBGL)
  colorMode(HSB, 360, 100, 100)
  scene = await loadSplat(SAMPLE, { chunkSize: 30000 })

  const { min, max } = scene.bounds
  const center = min.map((v, i) => (v + max[i]) / 2)
  s = 400 / Math.hypot(...max.map((v, i) => v - min[i]))
  camera(center[0] * s, center[1] * s - 120, center[2] * s + 400, ...center.map((v) => v * s), 0, 1, 0)
}

function draw() {
  background(0, 0, 8)
  orbitControl()
  if (!scene) return

  scene.chunks.forEach((chunk, i) => {
    stroke((i * 47) % 360, 80, 100)

    strokeWeight(1)
    noFill()
    push()
    translate(...chunk.center.map((v) => v * s))
    box(...chunk.max.map((v, a) => (v - chunk.min[a]) * s))
    pop()

    // Every 15th splat of the chunk
    strokeWeight(2)
    beginShape(POINTS)
    for (let n = 0; n < chunk.count; n += 15) {
      const p = chunk.indices[n] * 3
      const { positions } = scene.data
      vertex(positions[p] * s, positions[p + 1] * s, positions[p + 2] * s)
    }
    endShape()
  })
}
