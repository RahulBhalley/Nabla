import Foundation
@preconcurrency import Metal

/// Our Metal matrix multiply. Each threadgroup is one SIMD group computing a 16x16 tile of
/// the result from 8x8 pieces. Interior tiles read the buffers directly; pieces that hang
/// over an edge are staged in threadgroup memory with zero padding.
private let shaderSource = """
  #include <metal_stdlib>
  using namespace metal;

  struct Shape { uint rows; uint inner; uint columns; };

  // Loads the 8x8 piece of `source` that starts at (row, column), with zeros outside it.
  template <typename T>
  static simdgroup_float8x8 load_staged(
      device const T* source, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    simdgroup_float8x8 piece;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < 64; i += 32) {
      const uint y = row + i / 8;
      const uint x = column + i % 8;
      staging[i] = y < rows && x < columns ? source[y * columns + x] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(piece, staging);
    return piece;
  }

  static simdgroup_float8x8 load_piece(
      device const float* source, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    if (row + 8 <= rows && column + 8 <= columns) {
      simdgroup_float8x8 piece;
      simdgroup_load(piece, source + row * columns + column, columns);
      return piece;
    }
    return load_staged(source, rows, columns, row, column, staging, thread_index);
  }

  static simdgroup_float8x8 load_piece(
      device const half* source, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    return load_staged(source, rows, columns, row, column, staging, thread_index);
  }

  template <typename T>
  static void store_staged(
      simdgroup_float8x8 piece, device T* c, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(piece, staging);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < 64; i += 32) {
      const uint r = row + i / 8;
      const uint q = column + i % 8;
      if (r < rows && q < columns) c[r * columns + q] = staging[i];
    }
  }

  static void store_piece(
      simdgroup_float8x8 piece, device float* c, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    if (row + 8 <= rows && column + 8 <= columns) {
      simdgroup_store(piece, c + row * columns + column, columns);
      return;
    }
    store_staged(piece, c, rows, columns, row, column, staging, thread_index);
  }

  static void store_piece(
      simdgroup_float8x8 piece, device half* c, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    store_staged(piece, c, rows, columns, row, column, staging, thread_index);
  }

  static float4 load4(device const float* p) { return float4(*(device const packed_float4*)p); }
  static float4 load4(device const half* p) { return float4(*(device const packed_half4*)p); }

  // For a few rows, such as the one token a language model writes at a time, whose tiles
  // would be mostly empty. Each threadgroup computes 32 neighbouring columns of one row: its
  // threads share the inner axis and add their parts.
  kernel void thin_product(
      device const element* all_a [[buffer(0)]],
      device const weight* all_b [[buffer(1)]],
      device element* all_c [[buffer(2)]],
      constant Shape& shape [[buffer(3)]],
      uint3 group [[threadgroup_position_in_grid]],
      uint thread_index [[thread_index_in_threadgroup]]) {
    device const element* a = all_a + (ulong(group.z) * shape.rows + group.y) * shape.inner;
    device const weight* b = all_b + ulong(group.z) * shape.inner * shape.columns;
    device element* c = all_c + (ulong(group.z) * shape.rows + group.y) * shape.columns;
    const uint first = group.x * 32;
    if (first + 32 <= shape.columns) {
      float4 sum[8];
      for (uint i = 0; i < 8; i++) sum[i] = 0.0f;
      for (uint k = thread_index; k < shape.inner; k += 32) {
        const float value = a[k];
        device const weight* row = b + ulong(k) * shape.columns + first;
        for (uint i = 0; i < 8; i++) sum[i] += value * load4(row + 4 * i);
      }
      for (uint i = 0; i < 8; i++) {
        const float4 total = simd_sum(sum[i]);
        if (thread_index == 0)
          for (uint j = 0; j < 4; j++) c[first + 4 * i + j] = total[j];
      }
      return;
    }
    for (uint column = first; column < shape.columns; column++) {
      float sum = 0.0f;
      for (uint k = thread_index; k < shape.inner; k += 32)
        sum += float(a[k]) * float(b[ulong(k) * shape.columns + column]);
      const float total = simd_sum(sum);
      if (thread_index == 0) c[column] = total;
    }
  }

  // The grid's depth is the batch, so that a whole batch of small products runs at once.
  kernel void matrix_product(
      device const element* all_a [[buffer(0)]],
      device const weight* all_b [[buffer(1)]],
      device element* all_c [[buffer(2)]],
      constant Shape& shape [[buffer(3)]],
      uint3 group [[threadgroup_position_in_grid]],
      uint thread_index [[thread_index_in_threadgroup]]) {
    device const element* a = all_a + ulong(group.z) * shape.rows * shape.inner;
    device const weight* b = all_b + ulong(group.z) * shape.inner * shape.columns;
    device element* c = all_c + ulong(group.z) * shape.rows * shape.columns;
    threadgroup float staging[64];
    const uint first_row = group.y * 8 * TILE;
    const uint first_column = group.x * 8 * TILE;
    simdgroup_float8x8 sum[TILE][TILE];
    for (uint y = 0; y < TILE; y++)
      for (uint x = 0; x < TILE; x++)
        sum[y][x] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < shape.inner; k += 8) {
      simdgroup_float8x8 left[TILE];
      simdgroup_float8x8 right[TILE];
      for (uint i = 0; i < TILE; i++) {
        left[i] = load_piece(
            a, shape.rows, shape.inner, first_row + 8 * i, k, staging, thread_index);
        right[i] = load_piece(
            b, shape.inner, shape.columns, k, first_column + 8 * i, staging, thread_index);
      }
      for (uint y = 0; y < TILE; y++)
        for (uint x = 0; x < TILE; x++)
          simdgroup_multiply_accumulate(sum[y][x], left[y], right[x], sum[y][x]);
    }

    for (uint y = 0; y < TILE; y++)
      for (uint x = 0; x < TILE; x++)
        store_piece(
            sum[y][x], c, shape.rows, shape.columns, first_row + 8 * y, first_column + 8 * x,
            staging, thread_index);
  }
  """

/// Elementwise, strided read and reduction kernels. Codes match GPUOperations.swift.
private let elementwiseSource = """
  #include <metal_stdlib>
  using namespace metal;

  // Metal has no erf. Near zero a Taylor series keeps the relative error small; further out,
  // Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7).
  static float error_function(float x) {
    const float a = abs(x);
    if (a < 0.5f) {
      const float q = x * x;
      return 1.12837917f * x
          * (1.0f + q * (-1.0f / 3 + q * (0.1f + q * (-1.0f / 42 + q / 216))));
    }
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float p = t * (0.254829592f + t * (-0.284496736f
        + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return copysign(1.0f - p * exp(-a * a), x);
  }

  kernel void unary(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float v = x[i];
    const float s = as_type<float>(p[1]);
    float r = 0.0f;
    switch (p[0]) {
      case 0: r = -v; break;
      case 1: r = exp(v); break;
      case 2: r = log(v); break;
      case 3: r = sqrt(v); break;
      // Metal's tanh gives NaN for large inputs; past 20 the answer is 1 in Float.
      case 4: r = abs(v) > 20.0f ? copysign(1.0f, v) : tanh(v); break;
      case 5: r = v > 0.0f ? v : 0.0f; break;
      case 6: r = 1.0f / (1.0f + exp(-v)); break;
      case 7: r = v * s; break;
      case 8: r = v / s; break;
      case 9: r = pow(v, s); break;
      case 10: r = 1.0f / v; break;
      case 11: r = 1.0f / (2.0f * v); break;
      case 12: r = 1.0f - v * v; break;
      case 13: r = v > 0.0f ? 1.0f : 0.0f; break;
      case 14: r = v * (1.0f - v); break;
      case 15: r = s * pow(v, s - 1.0f); break;
      case 16: r = abs(v); break;
      case 17: r = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f); break;
      case 18: r = error_function(v); break;
      case 19: r = v > 0.0f ? v + log(1.0f + exp(-v)) : log(1.0f + exp(v)); break;
    }
    out[i] = r;
  }

  kernel void binary(
      device const element* a [[buffer(0)]], device const element* b [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    // p[1] and p[2] are the operands' sizes: a smaller one repeats.
    const float x = a[i % p[1]];
    const float y = b[i % p[2]];
    float r = 0.0f;
    switch (p[0]) {
      case 0: r = x + y; break;
      case 1: r = x - y; break;
      case 2: r = x * y; break;
      case 3: r = x / y; break;
      case 4: r = x == y ? 1.0f : 0.0f; break;
      case 5: r = isnan(x) || x >= y ? x : y; break;
      case 6: r = x >= y ? 1.0f : 0.0f; break;
    }
    out[i] = r;
  }

  // The first largest of p[0] elements that are p[1] apart.
  kernel void argmax(
      device const element* x [[buffer(0)]], device int* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint start = (i / p[1]) * p[0] * p[1] + i % p[1];
    uint best = 0;
    element top = x[start];
    for (uint k = 1; k < p[0]; k++) {
      const element value = x[start + k * p[1]];
      if (value > top) {
        top = value;
        best = k;
      }
    }
    out[i] = int(best);
  }

  // Scaled dot product attention. p: heads, key value heads, queries, keys, key size / 4,
  // value size / 4, causal. One threadgroup per query; its threads split the keys, each keeping
  // a running softmax, and then combine them.
  kernel void attention(
      device const float4* queries [[buffer(0)]], device const float4* keys [[buffer(1)]],
      device const float4* values [[buffer(2)]], device float4* out [[buffer(3)]],
      constant uint* p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
      uint thread_index [[thread_index_in_threadgroup]]) {
    const uint heads = p[0], groups = p[1], count = p[2], total = p[3];
    const uint width = p[4], size = p[5];
    const uint i = row % count;
    const uint head = (row / count) % heads;
    const uint batch = row / (count * heads);
    const uint shared = batch * groups + head / (heads / groups);
    device const float4* query = queries + ulong(row) * width;
    device const float4* key = keys + ulong(shared) * total * width;
    device const float4* value = values + ulong(shared) * total * size;
    const uint limit = p[6] ? total - count + i + 1 : total;
    const float scale = 1.0f / sqrt(float(4 * width));

    float4 mixed[64];
    for (uint d = 0; d < size; d++) mixed[d] = 0.0f;
    float largest = -INFINITY;
    float sum = 0.0f;
    for (uint j = thread_index; j < limit; j += 32) {
      float score = 0.0f;
      for (uint d = 0; d < width; d++) score += dot(query[d], key[j * width + d]);
      score *= scale;
      if (score > largest) {
        const float shrink = exp(largest - score);
        sum *= shrink;
        for (uint d = 0; d < size; d++) mixed[d] *= shrink;
        largest = score;
      }
      const float weight = exp(score - largest);
      sum += weight;
      for (uint d = 0; d < size; d++) mixed[d] += weight * value[j * size + d];
    }
    const float highest = simd_max(largest);
    const float share = largest == -INFINITY ? 0.0f : exp(largest - highest);
    const float whole = simd_sum(sum * share);
    for (uint d = 0; d < size; d++) {
      const float4 result = simd_sum(mixed[d] * share) / whole;
      if (thread_index == 0) out[ulong(row) * size + d] = result;
    }
  }

  // RMS normalization of rows of p[0] numbers, one threadgroup a row. p[1] is epsilon.
  kernel void rms_norm(
      device const element* x [[buffer(0)]], device const element* weights [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint row [[threadgroup_position_in_grid]],
      uint thread_index [[thread_index_in_threadgroup]]) {
    const uint width = p[0];
    const ulong start = ulong(row) * width;
    float square = 0.0f;
    for (uint i = thread_index; i < width; i += 32) {
      const float value = x[start + i];
      square += value * value;
    }
    const float scale = rsqrt(simd_sum(square) / float(width) + as_type<float>(p[1]));
    for (uint i = thread_index; i < width; i += 32)
      out[start + i] = float(x[start + i]) * scale * float(weights[i]);
  }

  // Rotary positions for [..., tokens, size]. p: tokens, size.
  kernel void rotate_pairs(
      device const element* x [[buffer(0)]], device const element* cosine [[buffer(1)]],
      device const element* sine [[buffer(2)]], device element* out [[buffer(3)]],
      constant uint* p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint size = p[1], half_size = size / 2;
    const uint column = i % size;
    const uint place = ((i / size) % p[0]) * size + column;
    const float turned = column < half_size ? -float(x[i + half_size]) : float(x[i - half_size]);
    out[i] = float(x[i]) * float(cosine[place]) + turned * float(sine[place]);
  }

  // p: two key words, rate, scale. The same numbers as `Tensor.dropoutMask` on the CPU.
  kernel void dropoutMask(
      device element* out [[buffer(0)]], constant uint* p [[buffer(1)]],
      uint i [[thread_position_in_grid]]) {
    uint x = i + p[0];
    for (uint round = 0; round < 2; round++) {
      if (round == 1) x ^= p[1];
      x ^= x >> 16;
      x *= 0x85EBCA6Bu;
      x ^= x >> 13;
      x *= 0xC2B2AE35u;
      x ^= x >> 16;
    }
    const float draw = float(x >> 8) * 0x1p-24f;
    out[i] = draw < as_type<float>(p[2]) ? 0.0f : as_type<float>(p[3]);
  }

  // p: rank, 8 sizes, 8 strides, first element.
  kernel void strided(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    uint offset = p[17];
    for (int axis = int(p[0]) - 1; axis >= 0; axis--) {
      offset += (rest % p[1 + axis]) * p[9 + axis];
      rest /= p[1 + axis];
    }
    out[i] = x[offset];
  }

  // Converts to the other element type.
  kernel void convert(
      device const element* x [[buffer(0)]], device other* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = other(x[i]);
  }

  // Joins [outer, p0] and [outer, p1] along the second axis.
  kernel void join(
      device const element* a [[buffer(0)]], device const element* b [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    const uint block = p[0] + p[1];
    const uint outer = i / block, k = i % block;
    out[i] = k < p[0] ? a[outer * p[0] + k] : b[outer * p[1] + k - p[0]];
  }

  // The reverse of a slice. p: inner, full size, first, count. Zero outside the slice.
  kernel void place(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint column = i % p[0];
    const uint k = (i / p[0]) % p[1];
    const uint outer = i / (p[0] * p[1]);
    const bool inside = k >= p[2] && k < p[2] + p[3];
    out[i] = inside ? x[(outer * p[3] + k - p[2]) * p[0] + column] : element(0);
  }

  // Row selection. p: row width.
  kernel void take(
      device const element* x [[buffer(0)]], device const uint* rows [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    out[i] = x[rows[i / p[0]] * p[0] + i % p[0]];
  }

  // Puts element `row` in column columns[row] of zeros. p: row width.
  kernel void unpick(
      device const element* x [[buffer(0)]], device const uint* columns [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    const uint row = i / p[0];
    out[i] = columns[row] == i % p[0] ? x[row] : element(0);
  }

  // The reverse of row selection: each row adds up the places it was copied to, listed in
  // positions[starts[row] ..< starts[row + 1]], so no atomics are needed. p: row width, and 1 to
  // keep the largest value instead of adding.
  kernel void untake(
      device const element* x [[buffer(0)]], device const uint* starts [[buffer(1)]],
      device const uint* positions [[buffer(2)]], device element* out [[buffer(3)]],
      constant uint* p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint row = i / p[0], column = i % p[0];
    float sum = p[1] ? -INFINITY : 0.0f;
    for (uint j = starts[row]; j < starts[row + 1]; j++) {
      const float value = x[positions[j] * p[0] + column];
      sum = p[1] ? fmax(sum, value) : sum + value;
    }
    out[i] = sum;
  }

  // p: size, inner, chunk, chunks, largest. Input [outer, size, inner].
  kernel void reduce(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint size = p[0], inner = p[1], chunk = p[2], chunks = p[3];
    const uint column = i % inner;
    const uint part = (i / inner) % chunks;
    const uint outer = i / (inner * chunks);
    const uint first = part * chunk;
    const uint last = min(first + chunk, size);
    const uint base = outer * size * inner + column;
    float result = p[4] ? x[base + first * inner] : 0.0f;
    for (uint k = p[4] ? first + 1 : first; k < last; k++) {
      const float v = x[base + k * inner];
      if (p[4]) {
        if (v > result || isnan(v)) result = v;
      } else {
        result += v;
      }
    }
    out[i] = result;
  }

  // Window p: channels, then 3 each of input sizes, window sizes, strides, padding,
  // dilation and places.
  kernel void patches(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    const uint c = rest % p[0]; rest /= p[0];
    uint k[3], o[3];
    for (int a = 2; a >= 0; a--) { k[a] = rest % p[4 + a]; rest /= p[4 + a]; }
    for (int a = 2; a >= 0; a--) { o[a] = rest % p[16 + a]; rest /= p[16 + a]; }
    uint offset = rest;  // the batch
    bool inside = true;
    for (int a = 0; a < 3; a++) {
      const int y = int(o[a] * p[7 + a] + k[a] * p[13 + a]) - int(p[10 + a]);
      inside = inside && y >= 0 && y < int(p[1 + a]);
      offset = offset * p[1 + a] + uint(max(y, 0));
    }
    out[i] = inside ? x[offset * p[0] + c] : element(0);
  }

  // Each input element gathers from the windows that contain it, so no atomics are needed.
  kernel void unpatches(
      device const element* x [[buffer(0)]], device element* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    const uint c = rest % p[0]; rest /= p[0];
    int y[3];
    for (int a = 2; a >= 0; a--) { y[a] = int(rest % p[1 + a]) + int(p[10 + a]); rest /= p[1 + a]; }
    const uint b = rest;
    float sum = 0.0f;
    uint o[3];
    for (uint k0 = 0; k0 < p[4]; k0++) {
      const int t0 = y[0] - int(k0 * p[13]);
      if (t0 < 0 || t0 % int(p[7]) != 0 || uint(t0) / p[7] >= p[16]) continue;
      o[0] = uint(t0) / p[7];
      for (uint k1 = 0; k1 < p[5]; k1++) {
        const int t1 = y[1] - int(k1 * p[14]);
        if (t1 < 0 || t1 % int(p[8]) != 0 || uint(t1) / p[8] >= p[17]) continue;
        o[1] = uint(t1) / p[8];
        for (uint k2 = 0; k2 < p[6]; k2++) {
          const int t2 = y[2] - int(k2 * p[15]);
          if (t2 < 0 || t2 % int(p[9]) != 0 || uint(t2) / p[9] >= p[18]) continue;
          o[2] = uint(t2) / p[9];
          const uint place = ((b * p[16] + o[0]) * p[17] + o[1]) * p[18] + o[2];
          sum += x[(((place * p[4] + k0) * p[5] + k1) * p[6] + k2) * p[0] + c];
        }
      }
    }
    out[i] = sum;
  }

  // Copies the listed elements. An index of all ones takes `fill` instead.
  kernel void gather(
      device const element* x [[buffer(0)]], device const uint* from [[buffer(1)]],
      device element* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    out[i] = from[i] == 0xffffffff ? element(as_type<float>(p[0])) : x[from[i]];
  }

  // A weight [outputs, inputs] in ggml's block formats, times x [rows, inputs].
  static float half_at(device const uchar* p) {
    return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8))));
  }

  // The 32 weights numbered 32 * run onwards in a row.
  static void decode_run(device const uchar* row, uint run, uint format, thread float* w) {
    if (format == 0) {
      device const float* v = (device const float*)row + 32 * run;
      for (uint j = 0; j < 32; j++) w[j] = v[j];
    } else if (format == 1) {
      device const half* v = (device const half*)row + 32 * run;
      for (uint j = 0; j < 32; j++) w[j] = float(v[j]);
    } else if (format == 30) {
      device const ushort* v = (device const ushort*)row + 32 * run;
      for (uint j = 0; j < 32; j++) w[j] = as_type<float>(uint(v[j]) << 16);
    } else if (format == 8) {
      device const uchar* block = row + 34 * run;
      const float d = half_at(block);
      for (uint j = 0; j < 32; j++) w[j] = d * float(as_type<char>(block[2 + j]));
    } else if (format == 2) {
      device const uchar* block = row + 18 * run;
      const float d = half_at(block);
      for (uint j = 0; j < 16; j++) {
        w[j] = d * float(int(block[2 + j] & 15) - 8);
        w[j + 16] = d * float(int(block[2 + j] >> 4) - 8);
      }
    } else if (format == 6) {
      device const uchar* block = row + 22 * run;
      const float d = half_at(block);
      const uint high = uint(block[2]) | (uint(block[3]) << 8) | (uint(block[4]) << 16)
          | (uint(block[5]) << 24);
      for (uint j = 0; j < 16; j++) {
        const uint first = (block[6 + j] & 15) | (((high >> j) << 4) & 16);
        const uint second = (block[6 + j] >> 4) | ((high >> (j + 12)) & 16);
        w[j] = d * float(int(first) - 16);
        w[j + 16] = d * float(int(second) - 16);
      }
    } else if (format == 12) {
      // Blocks of 256: four groups of 64, whose halves are the low and the high four bits.
      device const uchar* block = row + 144 * (run / 8);
      const uint group = (run / 2) % 4, upper = run % 2, j = 2 * group + upper;
      device const uchar* s = block + 4;
      const uint a = j < 4 ? uint(s[j] & 63) : uint((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
      const uint b = j < 4 ? uint(s[j + 4] & 63) : uint((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
      const float scale = half_at(block) * float(a), shift = half_at(block + 2) * float(b);
      device const uchar* q = block + 16 + 32 * group;
      for (uint l = 0; l < 32; l++) {
        w[l] = scale * float(upper ? q[l] >> 4 : q[l] & 15) - shift;
      }
    } else {
      // Blocks of 256: two halves of 128, each four runs of 32.
      device const uchar* block = row + 210 * (run / 8);
      const uint n = (run / 4) % 2, i = run % 4;
      const float d = half_at(block + 208);
      device const uchar* low = block + 64 * n + 32 * (i % 2);
      device const uchar* high = block + 128 + 32 * n;
      for (uint l = 0; l < 32; l++) {
        const uint four = i < 2 ? low[l] & 15 : low[l] >> 4;
        const uint value = four | (((high[l] >> (2 * i)) & 3) << 4);
        const float scale = float(as_type<char>(block[192 + 8 * n + l / 16 + 2 * i]));
        w[l] = d * scale * float(int(value) - 32);
      }
    }
  }

  static float dot32(thread const float* w, device const float* x) {
    float4 sum = 0;
    for (uint j = 0; j < 32; j += 4) {
      sum += float4(w[j], w[j + 1], w[j + 2], w[j + 3]) * float4(*(device const packed_float4*)(x + j));
    }
    return sum.x + sum.y + sum.z + sum.w;
  }

  // Many outputs: one thread makes one output for up to 8 rows, decoding each weight once.
  kernel void quantized(
      device const float* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
      device float* result [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint id [[thread_position_in_grid]]) {
    const uint rows = p[0], inputs = p[1], outputs = p[2], format = p[3], row_bytes = p[4];
    const uint output = id % outputs, first = (id / outputs) * 8;
    const uint count = min(rows - first, 8u);
    float sums[8] = {0};
    float w[32];
    for (uint run = 0; run < inputs / 32; run++) {
      decode_run(weights + ulong(output) * row_bytes, run, format, w);
      for (uint r = 0; r < count; r++) sums[r] += dot32(w, x + ulong(first + r) * inputs + 32 * run);
    }
    for (uint r = 0; r < count; r++) result[ulong(first + r) * outputs + output] = sums[r];
  }

  // Few outputs: each has a whole SIMD group, whose lanes share out the runs, as `thin_product`
  // does. One thread would be slow, being only as fast as a single core of the GPU.
  kernel void quantized_split(
      device const float* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
      device float* result [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p[0], inputs = p[1], outputs = p[2], format = p[3], row_bytes = p[4];
    const uint output = id % outputs, first = (id / outputs) * 8;
    const uint count = min(rows - first, 8u);
    float sums[8] = {0};
    float w[32];
    for (uint run = lane; run < inputs / 32; run += 32) {
      decode_run(weights + ulong(output) * row_bytes, run, format, w);
      for (uint r = 0; r < count; r++) sums[r] += dot32(w, x + ulong(first + r) * inputs + 32 * run);
    }
    for (uint r = 0; r < count; r++) {
      const float total = simd_sum(sums[r]);
      if (lane == 0) result[ulong(first + r) * outputs + output] = total;
    }
  }
  """

enum MetalKernel: String, CaseIterable {
  case unary, binary, strided, reduce, patches, unpatches, gather, convert, join, place, take, untake
  case dropoutMask, unpick, argmax, attention, quantized, quantizedSplit = "quantized_split"
  case rmsNorm = "rms_norm", rotatePairs = "rotate_pairs"
}

/// One serial queue of GPU work. Dispatches are collected into a command buffer and run in
/// order; nothing waits until somebody reads a result.
final class MetalBackend: @unchecked Sendable {
  static let shared = MetalBackend()

  /// Dispatches per command buffer before it is sent to the GPU.
  private static let batchSize = 32
  /// With the GPU out of work, a command buffer is sent after this many dispatches.
  private static let starvedBatchSize = 4
  /// Command buffers the CPU may run ahead by, which bounds the memory held by queued work.
  private static let maximumInFlight = 4
  /// Queued work keeps every output alive until the GPU finishes it, so large tensors send
  /// the command buffer early and make the CPU wait sooner.
  private static let batchBytes = 256 << 20
  private static let maximumBytesInFlight = 512 << 20

  private let device: MTLDevice
  private let queue: MTLCommandQueue
  // Indexed by whether the elements are Float16.
  private var pipelines: [Bool: [MetalKernel: MTLComputePipelineState]] = [:]
  /// By tile size in 8x8 blocks: 3 is faster for large matrices, 2 for small ones.
  private var matrixPipelines: [Bool: [Int: MTLComputePipelineState]] = [:]
  /// `Float` times `Float16` into `Float`, by tile size.
  private var mixedPipelines: [Int: MTLComputePipelineState] = [:]
  /// For up to `thinRows` rows: `Float`, `Float16`, and mixed.
  private var thinPipelines: [String: MTLComputePipelineState] = [:]
  private static let thinRows = 8

  // Guarded by `lock`.
  private let lock = NSLock()
  private var commands: MTLCommandBuffer?
  private var encoder: MTLComputeCommandEncoder?
  private var encoded = 0
  private var encodedBytes = 0
  private var inFlight: [(buffer: MTLCommandBuffer, bytes: Int)] = []

  // Creating a buffer costs far more than encoding a small operation, so the buffers of
  // tensors that are gone are kept and used again. Guarded by `poolLock`, which is separate
  // because a tensor can be freed while `lock` is held.
  private static let maximumPooledBytes = 256 << 20
  private let poolLock = NSLock()
  private var pool: [Int: [MTLBuffer]] = [:]
  private var pooledBytes = 0

  private init?() {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
    else { return nil }
    // Keep NaN and infinity behaving as they do on the CPU.
    let options = MTLCompileOptions()
    if #available(macOS 15, *) { options.mathMode = .safe } else { options.fastMathEnabled = false }
    do {
      func pipeline(_ library: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
        try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
      }
      for half in [false, true] {
        let types =
          half
          ? "#define HALF 1\ntypedef half element;\ntypedef float other;\n"
          : "#define HALF 0\ntypedef float element;\ntypedef half other;\n"
        for tile in [2, 3] {
          let weight = "#define TILE \(tile)\ntypedef element weight;\n"
          let matrix = try device.makeLibrary(
            source: types + weight + shaderSource, options: options)
          matrixPipelines[half, default: [:]][tile] = try pipeline(matrix, "matrix_product")
          thinPipelines[half ? "half" : "float"] = try pipeline(matrix, "thin_product")
          if !half {
            let mixed = try device.makeLibrary(
              source: types + "#define TILE \(tile)\ntypedef half weight;\n" + shaderSource,
              options: options)
            mixedPipelines[tile] = try pipeline(mixed, "matrix_product")
            thinPipelines["mixed"] = try pipeline(mixed, "thin_product")
          }
        }
        let elementwise = try device.makeLibrary(source: types + elementwiseSource, options: options)
        pipelines[half] = try Dictionary(
          uniqueKeysWithValues: MetalKernel.allCases.map {
            ($0, try pipeline(elementwise, $0.rawValue))
          })
      }
    } catch {
      preconditionFailure("our Metal shaders failed to compile: \(error)")
    }
    // The matrix kernel assumes 32 wide SIMD groups, which Apple GPUs have.
    let tiled = matrixPipelines.values.flatMap(\.values) + mixedPipelines.values
    guard tiled.allSatisfy({ $0.threadExecutionWidth == 32 })
    else { return nil }
    self.device = device
    self.queue = queue
  }

  func makeBuffer(copying bytes: UnsafeRawBufferPointer) -> MTLBuffer {
    guard
      let buffer = device.makeBuffer(
        bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
    else { preconditionFailure("the GPU is out of memory") }
    return buffer
  }

  /// Takes back the buffer of a tensor that no longer exists. Queued work may still use it,
  /// which is safe: it only becomes the output of later work, and the queue runs in order.
  func recycle(_ buffer: MTLBuffer) {
    poolLock.lock()
    defer { poolLock.unlock() }
    // Shapes have changed if the pool fills up, so start over.
    // `allocatedSize` counts whole pages, which for small buffers is far more than `length`.
    let size = buffer.allocatedSize
    if pooledBytes + size > Self.maximumPooledBytes {
      pool = [:]
      pooledBytes = 0
    }
    guard size <= Self.maximumPooledBytes else { return }
    pool[buffer.length, default: []].append(buffer)
    pooledBytes += size
  }

  /// A buffer for a kernel to write, with unspecified contents.
  private func outputBuffer(length: Int) -> MTLBuffer? {
    poolLock.lock()
    let reused = pool[length]?.popLast()
    if let reused { pooledBytes -= reused.allocatedSize }
    poolLock.unlock()
    return reused ?? device.makeBuffer(length: length, options: .storageModeShared)
  }

  /// Queues one kernel. Inputs take the first buffer slots, then the output, then parameters.
  func run<Element>(
    _ kernel: MetalKernel, inputs: [MTLBuffer], outputBytes: Int, parameters: [UInt32],
    threads: Int, half: Bool
  ) -> Storage<Element>.Resident {
    let pipeline = pipelines[half]![kernel]!
    return encode(outputBytes: outputBytes) { encoder, output in
      encoder.setComputePipelineState(pipeline)
      for (index, input) in inputs.enumerated() { encoder.setBuffer(input, offset: 0, index: index) }
      encoder.setBuffer(output, offset: 0, index: inputs.count)
      parameters.withUnsafeBytes {
        encoder.setBytes($0.baseAddress!, length: $0.count, index: inputs.count + 1)
      }
      let width = pipeline.maxTotalThreadsPerThreadgroup
      encoder.dispatchThreads(
        MTLSize(width: threads, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: min(width, threads), height: 1, depth: 1))
    }
  }

  /// Queues a kernel that takes one SIMD group for each of `rows` rows.
  func runRows<Element>(
    _ kernel: MetalKernel, inputs: [MTLBuffer], outputBytes: Int, parameters: [UInt32], rows: Int
  ) -> Storage<Element>.Resident {
    let pipeline = pipelines[false]![kernel]!
    return encode(outputBytes: outputBytes) { encoder, output in
      encoder.setComputePipelineState(pipeline)
      for (index, input) in inputs.enumerated() { encoder.setBuffer(input, offset: 0, index: index) }
      encoder.setBuffer(output, offset: 0, index: inputs.count)
      parameters.withUnsafeBytes {
        encoder.setBytes($0.baseAddress!, length: $0.count, index: inputs.count + 1)
      }
      encoder.dispatchThreadgroups(
        MTLSize(width: rows, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
  }

  func matrixProduct<Element>(
    _ a: MTLBuffer, _ b: MTLBuffer, batches: Int, rows: Int, inner: Int, columns: Int,
    halfWeights: Bool = false
  ) -> Storage<Element>.Resident {
    let stride = MemoryLayout<Element>.stride
    return encode(outputBytes: batches * rows * columns * stride) { encoder, output in
      var shape = (UInt32(rows), UInt32(inner), UInt32(columns))
      encoder.setBytes(&shape, length: 12, index: 3)
      encoder.setBuffer(a, offset: 0, index: 0)
      encoder.setBuffer(b, offset: 0, index: 1)
      encoder.setBuffer(output, offset: 0, index: 2)
      if rows <= Self.thinRows {
        let pipeline = thinPipelines[halfWeights ? "mixed" : stride == 2 ? "half" : "float"]!
        encoder.setComputePipelineState(pipeline)
        encoder.dispatchThreadgroups(
          MTLSize(width: (columns + 31) / 32, height: rows, depth: batches),
          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        return
      }
      let tile = rows >= 64 && columns >= 64 ? 3 : 2
      encoder.setComputePipelineState(
        halfWeights ? mixedPipelines[tile]! : matrixPipelines[stride == 2]![tile]!)
      let grid = MTLSize(
        width: (columns + 8 * tile - 1) / (8 * tile), height: (rows + 8 * tile - 1) / (8 * tile),
        depth: batches)
      let group = MTLSize(width: 32, height: 1, depth: 1)
      encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
    }
  }

  private func encode<Element>(
    outputBytes: Int, _ body: (MTLComputeCommandEncoder, MTLBuffer) -> Void
  ) -> Storage<Element>.Resident {
    lock.lock()
    defer { lock.unlock() }
    // Command buffers and encoders are autoreleased; drain them as we go.
    return autoreleasepool {
      if commands == nil {
        commands = queue.makeCommandBuffer()
        encoder = commands?.makeComputeCommandEncoder()
      }
      guard let commands, let encoder,
        let output = outputBuffer(length: outputBytes)
      else { preconditionFailure("the GPU is out of memory") }
      body(encoder, output)
      encoded += 1
      encodedBytes += outputBytes
      if encoded >= Self.batchSize || encodedBytes >= Self.batchBytes
        || (encoded >= Self.starvedBatchSize && isStarved)
      {
        submit()
      }
      return Storage<Element>.Resident(buffer: output, pending: commands)
    }
  }

  /// Whether everything sent to the GPU has finished. The lock must be held.
  private var isStarved: Bool {
    inFlight.last.map { $0.buffer.status == .completed } ?? true
  }

  /// Sends the open command buffer to the GPU. The lock must be held.
  private func submit() {
    guard let commands, let encoder else { return }
    encoder.endEncoding()
    commands.commit()
    inFlight.append((commands, encodedBytes))
    self.commands = nil
    self.encoder = nil
    encoded = 0
    encodedBytes = 0
    var bytes = inFlight.reduce(0) { $0 + $1.bytes }
    while inFlight.count > Self.maximumInFlight || bytes > Self.maximumBytesInFlight {
      let oldest = inFlight.removeFirst()
      complete(oldest.buffer)
      bytes -= oldest.bytes
    }
  }

  private func complete(_ buffer: MTLCommandBuffer) {
    buffer.waitUntilCompleted()
    precondition(
      buffer.status == .completed, "GPU work failed: \(String(describing: buffer.error))")
  }

  /// Waits for one command buffer, sending it first if it is still open.
  func finish(_ buffer: MTLCommandBuffer) {
    lock.lock()
    if buffer === commands { submit() }
    lock.unlock()
    complete(buffer)
  }

  func synchronize() {
    lock.lock()
    defer { lock.unlock() }
    submit()
    for entry in inFlight { complete(entry.buffer) }
    inFlight = []
  }
}
