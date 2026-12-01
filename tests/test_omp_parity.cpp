#include <gtest/gtest.h>

#include <cmath>

#include <samcore/sam_scan.hpp>
#include <samcore/signal/kernels.hpp>

// OpenMP correctness: kernels must produce identical results regardless of
// thread count.  Every test compares a parallel (multi-row) result against a
// serial reference, either hand-computed or the same kernel run one row at a
// time (below every OpenMP threshold).  ctest runs this group a second time
// with OMP_NUM_THREADS=1.

using namespace samcore;

namespace {

sam_scan make_scan(std::int64_t nlines, std::int64_t cols,
                   std::int64_t scanlen) {
    sam_header header(cols, nlines, scanlen, 100.0, 1000, 1.0);
    array2d<std::int8_t> data(static_cast<size_t>(nlines * cols),
                              static_cast<size_t>(scanlen));
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>(
                static_cast<int>(((i * 13 + j * 7) ^ (j >> 3)) % 120) - 60);
        }
    }
    return sam_scan::from_data(std::move(data), header);
}

// Row `s` of the scan as a single-row float matrix.
array2d<float> row_as_float(const sam_scan& h, size_t s) {
    array2d<float> out(1, h.data().cols());
    for (size_t j = 0; j < out.cols(); ++j) {
        out[0][j] = static_cast<float>(h.data()[s][j]);
    }
    return out;
}

} // namespace

TEST(omp_parity, ImagePower) {
    auto h = make_scan(16, 16, 512);
    auto img = h.image_power();
    // img is (nlines, cols); scan s sits at img[s / nc][s % nc].
    const size_t nc = static_cast<size_t>(h.cols());
    for (size_t s = 0; s < h.data().rows(); ++s) {
        double acc = 0.0;
        for (size_t j = 0; j < 512; ++j) {
            acc += static_cast<double>(h.data()[s][j]) * h.data()[s][j];
        }
        EXPECT_NEAR(img[s / nc][s % nc], static_cast<float>(acc), 1e-3);
    }
}

TEST(omp_parity, AlignZgate) {
    auto h = make_scan(8, 8, 400);
    // carve distinct peaks per scan
    for (size_t i = 0; i < h.data().rows(); ++i) {
        h.data()[i][(i * 17) % 300 + 30] = 100;
    }
    auto g = h.copy();
    g.align_zgate(0.5, 64);
    for (size_t i = 0; i < g.data().rows(); ++i) {
        EXPECT_EQ(g.data()[i][0], 100);
    }
}

TEST(omp_parity, DownsampleMean) {
    constexpr size_t factor = 8;
    auto h = make_scan(4, 4, 256);
    auto d = h.downsampled(factor, downsample_mode::mean);
    ASSERT_EQ(d.scanlen(), 32);
    for (size_t s = 0; s < h.data().rows(); ++s) {
        for (size_t i = 0; i < 32; ++i) {
            double acc = 0.0;
            for (size_t k = 0; k < factor; ++k) {
                acc += h.data()[s][i * factor + k];
            }
            // same summation order and truncation as the kernel
            EXPECT_EQ(d.data()[s][i],
                      static_cast<std::int8_t>(acc / static_cast<double>(factor)))
                << "scan " << s << " sample " << i;
        }
    }
}

TEST(omp_parity, StftMatchesPerRow) {
    auto h = make_scan(6, 6, 512);
    const auto st = h.compute_stft(128, 64);
    const size_t nf = st.zxx.size1();
    const size_t nt = st.zxx.size2();
    ASSERT_EQ(st.zxx.size0(), h.data().rows());
    for (size_t s = 0; s < h.data().rows(); ++s) {
        const auto ref = signal::stft(row_as_float(h, s), 100.0e6, 128, 64);
        ASSERT_EQ(ref.zxx.size1(), nf);
        ASSERT_EQ(ref.zxx.size2(), nt);
        for (size_t k = 0; k < nf * nt; ++k) {
            const auto a = st.zxx.flat()[s * nf * nt + k];
            const auto b = ref.zxx.flat()[k];
            ASSERT_TRUE(std::isfinite(a.real()) && std::isfinite(a.imag()));
            EXPECT_NEAR(a.real(), b.real(), 1e-5f * (1.0f + std::abs(b)));
            EXPECT_NEAR(a.imag(), b.imag(), 1e-5f * (1.0f + std::abs(b)));
        }
    }
}

TEST(omp_parity, PsdMatchesPerRow) {
    auto h = make_scan(6, 6, 512);
    const auto p = h.psd(128, 64);
    ASSERT_EQ(p.psd.rows(), h.data().rows());
    for (size_t s = 0; s < h.data().rows(); ++s) {
        const auto ref = signal::welch_psd(row_as_float(h, s), 100.0e6, 128, 64);
        ASSERT_EQ(ref.psd.cols(), p.psd.cols());
        for (size_t k = 0; k < p.psd.cols(); ++k) {
            EXPECT_NEAR(p.psd[s][k], ref.psd[0][k],
                        1e-5f * (1.0f + std::abs(ref.psd[0][k])))
                << "scan " << s << " bin " << k;
        }
    }
}
