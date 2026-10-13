#ifndef MXFP4_SERIAL_VERIFY_H
#define MXFP4_SERIAL_VERIFY_H
// Source self-check branch ordering and tolerance, with host storage decoding.
inline bool verify(const uint16_t* src, const uint16_t* dst, int numel, Format f) {
    bool ok = true;
    for (int i = 0; i < numel; ++i) {
        const float s = decode(src[i], f), d = decode(dst[i], f);
        float expected = s;
        if (s == 0.25f) expected = 0.f;
        else if (s == 0.75f || s == 1.25f) expected = 1.f;
        else if (s == 1.75f || s == 2.5f) expected = 2.f;
        else if (s == 3.5f || s == 5.f) expected = 4.f;
        else if (s > 0.5f && s < 0.75f) expected = 0.5f;
        else if (s > 0.f && s < 0.25f) expected = 0.f;
        else if (s > 0.25f && s < 0.5f) expected = 0.5f;
        else if (s > 0.75f && s < 1.f) expected = 1.f;
        else if (s < -0.5f && s > -0.75f) expected = -0.5f;
        else if (s < 0.f && s > -0.25f) expected = -0.f;
        else if (s < -0.25f && s > -0.5f) expected = -0.5f;
        else if (s < -0.75f && s > -1.f) expected = -1.f;
        else {
            if (std::fabs(s - d) > 1e-3f) ok = false;
            if (!ok) { std::printf("%f %f\n", s, d); break; }
            continue;
        }
        if (d != expected) { std::printf("%f %f\n", s, d); ok = false; break; }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}
#endif
