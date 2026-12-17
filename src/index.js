import quickselect from 'quickselect'
import {
  readFile,
  materializeToDataTable,
  createChunkDataPool,
  MemoryReadFileSystem,
} from '@playcanvas/splat-transform'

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
// coordinate frame.
const parseSplats = async (source, { format } = {}) => {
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
  const out = {
    count,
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

function splat(p5, fn) {
  class Splat {
    constructor(data, chunks) {
      this.data = data
      this.chunks = chunks
    }

    get count() {
      return this.data.count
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

  fn.loadSplat = async function (source, { chunkSize = 50000, format } = {}) {
    const data = await parseSplats(source, { format })
    return new Splat(data, buildChunks(data.positions, data.count, chunkSize))
  }
}

if (typeof p5 !== 'undefined') {
  p5.registerAddon(splat)
}
