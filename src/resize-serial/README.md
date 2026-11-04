# Serial Resize coordinate repair

The output-to-input x ratio is float(input width)/output width; y uses heights.
The host now supplies these to the corresponding o2i_fx/o2i_fy parameters,
correcting integer truncation and swapped arguments. Kernel formulas, pixel
types, input pattern, channel grouping and repeat counts are unchanged.

The supplied sampling convention is retained: nearest mode uses positive
half-pixel centers, lroundf and upper-edge clamping. The original unsigned
integer bilinear implementation casts fractional weights to the pixel type;
those weights truncate to zero. Verification retains this explicit finite
operation and does not claim conventional real-valued bilinear interpolation.
No rounding, tie, border, dtype or tolerance policy is replaced. All original
sources and previous failures remain in verification evidence.
