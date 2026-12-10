const packedMatrices = new WeakMap();
function pack(w, rows, cols, lanes) {
    let variants = packedMatrices.get(w);
    if (!variants) {
        variants = new Map();
        packedMatrices.set(w, variants);
    }
    let data = variants.get(lanes);
    if (!data) {
        data = new Float32Array(w.length);
        for (let row = 0; row < rows; row += lanes)
            for (let j = 0; j < cols; j++)
                for (let k = 0; k < lanes; k++)
                    data[((row / lanes) * cols + j) * lanes + k] =
                        w[(row + k) * cols + j];
        variants.set(lanes, data);
    }
    return data;
}
export function matvec(w, x, rows, cols, bias, kernel, out = new Float32Array(rows)) {
    if (kernel === "rows8" && rows % 8 === 0) {
        for (let row = 0; row < rows; row += 8) {
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            const offset = row * cols;
            for (let j = 0; j < cols; j++) {
                const v = x[j];
                s0 += w[offset + 0 * cols + j] * v;
                s1 += w[offset + 1 * cols + j] * v;
                s2 += w[offset + 2 * cols + j] * v;
                s3 += w[offset + 3 * cols + j] * v;
                s4 += w[offset + 4 * cols + j] * v;
                s5 += w[offset + 5 * cols + j] * v;
                s6 += w[offset + 6 * cols + j] * v;
                s7 += w[offset + 7 * cols + j] * v;
            }
            out[row + 0] = s0 + (bias?.[row + 0] ?? 0);
            out[row + 1] = s1 + (bias?.[row + 1] ?? 0);
            out[row + 2] = s2 + (bias?.[row + 2] ?? 0);
            out[row + 3] = s3 + (bias?.[row + 3] ?? 0);
            out[row + 4] = s4 + (bias?.[row + 4] ?? 0);
            out[row + 5] = s5 + (bias?.[row + 5] ?? 0);
            out[row + 6] = s6 + (bias?.[row + 6] ?? 0);
            out[row + 7] = s7 + (bias?.[row + 7] ?? 0);
        }
        return out;
    }
    if (kernel === "packed16" && rows % 16 === 0) {
        const packed = pack(w, rows, cols, 16);
        for (let row = 0; row < rows; row += 16) {
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
            const offset = row * cols;
            for (let j = 0; j < cols; j++) {
                const v = x[j];
                s0 += packed[offset + j * 16 + 0] * v;
                s1 += packed[offset + j * 16 + 1] * v;
                s2 += packed[offset + j * 16 + 2] * v;
                s3 += packed[offset + j * 16 + 3] * v;
                s4 += packed[offset + j * 16 + 4] * v;
                s5 += packed[offset + j * 16 + 5] * v;
                s6 += packed[offset + j * 16 + 6] * v;
                s7 += packed[offset + j * 16 + 7] * v;
                s8 += packed[offset + j * 16 + 8] * v;
                s9 += packed[offset + j * 16 + 9] * v;
                s10 += packed[offset + j * 16 + 10] * v;
                s11 += packed[offset + j * 16 + 11] * v;
                s12 += packed[offset + j * 16 + 12] * v;
                s13 += packed[offset + j * 16 + 13] * v;
                s14 += packed[offset + j * 16 + 14] * v;
                s15 += packed[offset + j * 16 + 15] * v;
            }
            out[row + 0] = s0 + (bias?.[row + 0] ?? 0);
            out[row + 1] = s1 + (bias?.[row + 1] ?? 0);
            out[row + 2] = s2 + (bias?.[row + 2] ?? 0);
            out[row + 3] = s3 + (bias?.[row + 3] ?? 0);
            out[row + 4] = s4 + (bias?.[row + 4] ?? 0);
            out[row + 5] = s5 + (bias?.[row + 5] ?? 0);
            out[row + 6] = s6 + (bias?.[row + 6] ?? 0);
            out[row + 7] = s7 + (bias?.[row + 7] ?? 0);
            out[row + 8] = s8 + (bias?.[row + 8] ?? 0);
            out[row + 9] = s9 + (bias?.[row + 9] ?? 0);
            out[row + 10] = s10 + (bias?.[row + 10] ?? 0);
            out[row + 11] = s11 + (bias?.[row + 11] ?? 0);
            out[row + 12] = s12 + (bias?.[row + 12] ?? 0);
            out[row + 13] = s13 + (bias?.[row + 13] ?? 0);
            out[row + 14] = s14 + (bias?.[row + 14] ?? 0);
            out[row + 15] = s15 + (bias?.[row + 15] ?? 0);
        }
        return out;
    }
    if (kernel === "packed8" && rows % 8 === 0) {
        const packed = pack(w, rows, cols, 8);
        for (let row = 0; row < rows; row += 8) {
            let a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0, offset = row * cols;
            for (let j = 0; j < cols; j++, offset += 8) {
                const v = x[j];
                a += packed[offset] * v;
                b += packed[offset + 1] * v;
                c += packed[offset + 2] * v;
                d += packed[offset + 3] * v;
                e += packed[offset + 4] * v;
                f += packed[offset + 5] * v;
                g += packed[offset + 6] * v;
                h += packed[offset + 7] * v;
            }
            out[row] = a + (bias?.[row] ?? 0);
            out[row + 1] = b + (bias?.[row + 1] ?? 0);
            out[row + 2] = c + (bias?.[row + 2] ?? 0);
            out[row + 3] = d + (bias?.[row + 3] ?? 0);
            out[row + 4] = e + (bias?.[row + 4] ?? 0);
            out[row + 5] = f + (bias?.[row + 5] ?? 0);
            out[row + 6] = g + (bias?.[row + 6] ?? 0);
            out[row + 7] = h + (bias?.[row + 7] ?? 0);
        }
        return out;
    }
    if ((kernel === "packed4" || kernel === "packed8" || kernel === "packed16") &&
        rows % 4 === 0) {
        const packed = pack(w, rows, cols, 4);
        for (let row = 0; row < rows; row += 4) {
            let a = 0, b = 0, c = 0, d = 0, offset = row * cols;
            for (let j = 0; j < cols; j++, offset += 4) {
                const v = x[j];
                a += packed[offset] * v;
                b += packed[offset + 1] * v;
                c += packed[offset + 2] * v;
                d += packed[offset + 3] * v;
            }
            out[row] = a + (bias?.[row] ?? 0);
            out[row + 1] = b + (bias?.[row + 1] ?? 0);
            out[row + 2] = c + (bias?.[row + 2] ?? 0);
            out[row + 3] = d + (bias?.[row + 3] ?? 0);
        }
        return out;
    }
    if (kernel === "rows4") {
        let row = 0;
        for (; row + 3 < rows; row += 4) {
            let a = 0, b = 0, c = 0, d = 0;
            const offset = row * cols;
            for (let j = 0; j < cols; j++) {
                const v = x[j];
                a += w[offset + j] * v;
                b += w[offset + cols + j] * v;
                c += w[offset + 2 * cols + j] * v;
                d += w[offset + 3 * cols + j] * v;
            }
            out[row] = a + (bias?.[row] ?? 0);
            out[row + 1] = b + (bias?.[row + 1] ?? 0);
            out[row + 2] = c + (bias?.[row + 2] ?? 0);
            out[row + 3] = d + (bias?.[row + 3] ?? 0);
        }
        for (; row < rows; row++) {
            let sum = 0;
            for (let j = 0; j < cols; j++)
                sum += w[row * cols + j] * x[j];
            out[row] = sum + (bias?.[row] ?? 0);
        }
        return out;
    }
    for (let row = 0; row < rows; row++) {
        let a = 0, b = 0, c = 0, d = 0, j = 0;
        const offset = row * cols;
        if (kernel === "unroll4")
            for (; j + 3 < cols; j += 4) {
                a += w[offset + j] * x[j];
                b += w[offset + j + 1] * x[j + 1];
                c += w[offset + j + 2] * x[j + 2];
                d += w[offset + j + 3] * x[j + 3];
            }
        for (; j < cols; j++)
            a += w[offset + j] * x[j];
        out[row] = a + b + c + d + (bias?.[row] ?? 0);
    }
    return out;
}
//# sourceMappingURL=kernels.js.map