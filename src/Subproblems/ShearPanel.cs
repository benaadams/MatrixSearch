using System.Buffers;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Eight signed elementary matrix-basis shears trained on the starting archive
        // that preserve T_4 = tr(XYZ) identically while exposing basis-dependent local
        // <2, 2, 2> failures in 282/284 single-frame clean records (0/8 on exact rank 48).
        internal static readonly (int Axis, int I, int J, int Sign)[] ShearPanel8 =
        [
            (0, 1, 2, -1),
            (1, 3, 0, +1),
            (1, 2, 0, +1),
            (0, 0, 2, +1),
            (0, 3, 2, +1),
            (2, 2, 0, -1),
            (0, 0, 1, -1),
            (0, 2, 0, -1),
        ];

        internal readonly record struct CompoundPlaneCut(
            int Axis1, int I1, int J1, int Sign1,
            int Axis2, int I2, int J2, int Sign2);

        // Twelve coupled two-shear SL_4(F_p)^3 plane-cut transformations spanning all three distinct
        // mode pairs (0, 1), (1, 2), and (2, 0). Every exact <4, 4, 4> identity scores 0/12, while
        // candidates that saturate 0/8 on single-axis ShearPanel8 expose oblique two-mode block defects.
        internal static readonly CompoundPlaneCut[] SecondaryPlaneCutPanel12 =
        [
            new(0, 0, 3, +1, 1, 1, 2, -1),
            new(1, 0, 2, -1, 2, 1, 3, +1),
            new(2, 0, 1, +1, 0, 2, 3, -1),
            new(0, 1, 3, -1, 1, 2, 0, +1),
            new(1, 1, 3, +1, 2, 3, 0, -1),
            new(2, 1, 2, -1, 0, 3, 0, +1),
            new(0, 2, 1, +1, 2, 0, 3, +1),
            new(1, 3, 2, -1, 0, 1, 0, +1),
            new(2, 3, 1, +1, 1, 0, 3, -1),
            new(0, 3, 1, +1, 1, 2, 3, +1),
            new(1, 0, 1, -1, 2, 2, 1, -1),
            new(2, 2, 3, +1, 0, 0, 3, -1),
        ];

        // Apply an exact tr(XYZ)-preserving elementary basis shear on mode axis (i != j):
        // row i of leg(axis) += scale * row j of leg(axis),
        // col j of leg((axis + 2) % 3) -= scale * col i of leg((axis + 2) % 3).
        // Passing Mod(-scale, p) inverts the transformation byte-for-byte.
        internal static void ApplyElementaryShear(ReadOnlySpan<int> src, Span<int> dest, int p, int axis, int i, int j, int scale)
        {
            int s = Mod(scale, p);
            for (int idx = 0; idx < src.Length; idx++)
                dest[idx] = Mod(src[idx], p);
            if (s == 0 || i == j)
                return;
            int prevAxis = (axis + 2) % 3;
            for (int t = 0; t < src.Length; t += Width)
            {
                for (int k = 0; k < 4; k++)
                {
                    int row = t + 16 * axis + k;
                    int col = t + 16 * prevAxis + 4 * k;
                    dest[row + 4 * i] = Mod(src[row + 4 * i] + s * src[row + 4 * j], p);
                    dest[col + j] = Mod(src[col + j] - s * src[col + i], p);
                }
            }
        }

        // Update basisInv48 so UnapplyBasisFrame(sheared, composed, p) restores the original unsheared factors.
        internal static int[] ComposeShearBasisInv48(int[]? prevBasisInv, int p, int axis, int i, int j, int scale)
        {
            int[] baseH = prevBasisInv is { Length: 48 } ? prevBasisInv : IdentityFrame48();
            int[] h = new int[48];
            for (int idx = 0; idx < 48; idx++)
                h[idx] = Mod(baseH[idx], p);
            int s = Mod(scale, p);
            if (s == 0 || i == j)
                return h;
            for (int r = 0; r < 4; r++)
            {
                int c = 16 * axis + 4 * r;
                h[c + j] = Mod(baseH[c + j] - s * baseH[c + i], p);
            }
            return h;
        }

        internal static void ApplyCompoundPlaneCutShear(
            ReadOnlySpan<int> src, Span<int> dest, Span<int> scratch, int p, in CompoundPlaneCut cut)
        {
            ApplyElementaryShear(src, scratch, p, cut.Axis1, cut.I1, cut.J1, cut.Sign1);
            ApplyElementaryShear(scratch, dest, p, cut.Axis2, cut.I2, cut.J2, cut.Sign2);
        }

        internal static void InvertCompoundPlaneCutShear(
            ReadOnlySpan<int> src, Span<int> dest, Span<int> scratch, int p, in CompoundPlaneCut cut)
        {
            ApplyElementaryShear(src, scratch, p, cut.Axis2, cut.I2, cut.J2, -cut.Sign2);
            ApplyElementaryShear(scratch, dest, p, cut.Axis1, cut.I1, cut.J1, -cut.Sign1);
        }

        internal static int[] ComposeCompoundPlaneCutBasisInv48(
            int[]? prevBasisInv, int p, in CompoundPlaneCut cut)
        {
            int[] h1 = ComposeShearBasisInv48(prevBasisInv, p, cut.Axis1, cut.I1, cut.J1, cut.Sign1);
            return ComposeShearBasisInv48(h1, p, cut.Axis2, cut.I2, cut.J2, cut.Sign2);
        }

        // Evaluates the 12-cut coupled two-shear SL_4(F_p)^3 panel when single-shear ShearPanel8 saturates at 0/8.
        internal static int EvaluateSecondaryPlaneCutPanel12(ReadOnlySpan<int> x, int p, out int firstFailCutIndex)
        {
            firstFailCutIndex = -1;
            if (p < 2 || x.Length == 0 || x.Length % Width != 0)
                return 0;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int[] buf = ArrayPool<int>.Shared.Rent(x.Length);
            int[] tmp = ArrayPool<int>.Shared.Rent(x.Length);
            var sheared = buf.AsSpan(0, x.Length);
            var scratch = tmp.AsSpan(0, x.Length);
            int failures = 0;
            for (int k = 0; k < SecondaryPlaneCutPanel12.Length; k++)
            {
                ApplyCompoundPlaneCutShear(x, sheared, scratch, p, in SecondaryPlaneCutPanel12[k]);
                bool ok = true;
                for (int b = 0; b < 216; b++)
                {
                    if (!IsBlockClean4Law(sheared, p, b, inv))
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                {
                    if (firstFailCutIndex < 0)
                        firstFailCutIndex = k;
                    failures++;
                }
            }
            ArrayPool<int>.Shared.Return(tmp);
            ArrayPool<int>.Shared.Return(buf);
            return failures;
        }

        // Evaluate the 8-shear invariance panel on a working-frame clean candidate,
        // short-circuiting each shear at its first failing <2, 2, 2> block.
        internal static int EvaluateShearPanel8(ReadOnlySpan<int> x, int p, out int firstFailShearIndex)
        {
            firstFailShearIndex = -1;
            if (p < 2 || x.Length == 0 || x.Length % Width != 0)
                return 0;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int[] buf = ArrayPool<int>.Shared.Rent(x.Length);
            try
            {
                var sheared = buf.AsSpan(0, x.Length);
                int failures = 0;
                for (int k = 0; k < ShearPanel8.Length; k++)
                {
                    var (axis, i, j, sign) = ShearPanel8[k];
                    ApplyElementaryShear(x, sheared, p, axis, i, j, sign);
                    bool ok = true;
                    for (int b = 0; b < 216; b++)
                    {
                        if (!IsBlockClean4Law(sheared, p, b, inv))
                        {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok)
                    {
                        if (firstFailShearIndex < 0)
                            firstFailShearIndex = k;
                        failures++;
                    }
                }
                return failures;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(buf);
            }
        }

        // Sample signed unit shears (scale in {+1, -1}) and pick the lowest-error frame
        // that preserves all four local <2, 2, 2> laws across all 216 blocks.
        internal static bool TrySelectPassingUnitShear(ReadOnlySpan<int> x, int p, int[]? basisInv, int seed,
            out int[] shearedX, out int[] shearedBasisInv, out (int Axis, int I, int J, int Scale) bestShear)
        {
            shearedX = [];
            shearedBasisInv = [];
            bestShear = default;
            if (p < 2 || x.Length == 0 || x.Length % Width != 0)
                return false;

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int[] trial = ArrayPool<int>.Shared.Rent(x.Length);
            int[] resBuf = ArrayPool<int>.Shared.Rent(4096);
            try
            {
                var sheared = trial.AsSpan(0, x.Length);
                int bestErr = int.MaxValue;
                bool found = false;
                int start = (seed & int.MaxValue) % 72;
                int tested = 0;
                for (int step = 0; step < 72 && tested < 24; step++)
                {
                    int idx = (start + step * 5) % 72;
                    int sign = (idx & 1) == 0 ? 1 : p - 1;
                    int rem = idx >> 1;
                    int axis = rem / 12;
                    int pair = rem % 12;
                    int i = pair / 3;
                    int j = pair % 3;
                    if (j >= i)
                        j++;

                    ApplyElementaryShear(x, sheared, p, axis, i, j, sign);
                    tested++;
                    bool allClean = true;
                    for (int b = 0; b < 216; b++)
                    {
                        if (!IsBlockClean4Law(sheared, p, b, inv))
                        {
                            allClean = false;
                            break;
                        }
                    }
                    if (!allClean)
                        continue;

                    FieldResidual(sheared, p, resBuf.AsSpan(0, 4096));
                    int err = 4096 - resBuf.AsSpan(0, 4096).Count(0);
                    if (err < bestErr)
                    {
                        bestErr = err;
                        bestShear = (axis, i, j, sign);
                        shearedX = sheared.ToArray();
                        found = true;
                    }
                }
                if (!found)
                    return false;
                shearedBasisInv = ComposeShearBasisInv48(basisInv, p, bestShear.Axis, bestShear.I, bestShear.J, bestShear.Scale);
                return true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(trial);
                ArrayPool<int>.Shared.Return(resBuf);
            }
        }
    }
}
