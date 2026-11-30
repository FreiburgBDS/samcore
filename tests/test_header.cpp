#include <gtest/gtest.h>

#include <samcore/sam_header.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace samcore;

TEST(sam_header, ConstructorAndDefaults) {
    sam_header h(100, 50, 2000, 100.0, 100, 1.5);
    EXPECT_EQ(h.scanspline, 100);
    EXPECT_EQ(h.nlines, 50);
    EXPECT_EQ(h.scanlen, 2000);
    EXPECT_EQ(h.samplerate, 100.0);
    EXPECT_EQ(h.tzero, 100);
    EXPECT_EQ(h.resolution, 1.5);
    EXPECT_FALSE(h.interpolated);
    EXPECT_TRUE(h.quality);
    EXPECT_EQ(h.downsample_factor, 1);
    EXPECT_TRUE(h.extra.empty());
    EXPECT_FALSE(h.input_range_v.has_value());
    EXPECT_FALSE(h.volts_per_lsb().has_value());
    EXPECT_FALSE(h.gain_db.has_value());
    EXPECT_FALSE(h.polarity_positive.has_value());
}

TEST(sam_header, TimeAxis) {
    sam_header h(1, 1, 4, 1000.0, 100, 1.0);
    // end-exclusive: t[i] = tzero + i / samplerate * 1e3
    auto t = h.time();
    ASSERT_EQ(t.size(), 4);
    EXPECT_DOUBLE_EQ(t[0], 100.0);
    EXPECT_DOUBLE_EQ(t[1], 101.0);
    EXPECT_DOUBLE_EQ(t[3], 103.0);
}

TEST(sam_header, TimeAxisWithRange) {
    sam_header h(1, 1, 100, 100.0, 0, 1.0);
    auto t = h.time(10, 20);
    ASSERT_EQ(t.size(), 10);
    EXPECT_DOUBLE_EQ(t[0], 100.0); // 10 ns/sample, first sample index 10
    EXPECT_DOUBLE_EQ(t[9], 190.0); // last sample index 19, end exclusive
}

TEST(sam_header, Equality) {
    sam_header a(1, 1, 10, 1, 0, 1);
    sam_header b(1, 1, 10, 1, 0, 1);
    sam_header c(1, 1, 11, 1, 0, 1);
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
}

TEST(sam_header, HashStable) {
    sam_header a(1, 1, 10, 1, 0, 1);
    sam_header b(1, 1, 10, 1, 0, 1);
    EXPECT_EQ(a.hash(), b.hash());
}

TEST(sam_header, HashDistinguishesFields) {
    sam_header a(1, 1, 10, 1, 0, 1);
    sam_header b = a;
    b.nlines = 2;
    EXPECT_NE(a.hash(), b.hash());
}

TEST(sam_header, HashIncludesExtra) {
    sam_header a(1, 1, 10, 1, 0, 1);
    sam_header b = a;
    a.extra["gain"] = std::int64_t{3};
    EXPECT_NE(a.hash(), b.hash());
    sam_header c = a;
    EXPECT_EQ(a.hash(), c.hash());
}

TEST(sam_header, OptionalFieldsInEqualityAndHash) {
    sam_header a(1, 1, 10, 1, 0, 1);
    sam_header b = a;
    b.gain_db = 15.0;
    EXPECT_NE(a, b);
    EXPECT_NE(a.hash(), b.hash());
    a.gain_db = 15.0;
    EXPECT_EQ(a, b);
    EXPECT_EQ(a.hash(), b.hash());
    // An explicit false polarity differs from unknown.
    b.polarity_positive = false;
    EXPECT_NE(a, b);
    EXPECT_NE(a.hash(), b.hash());
}

TEST(sam_header, VoltsPerLsbDerivedFromInputRange) {
    sam_header h(1, 1, 10, 1, 0, 1);
    EXPECT_FALSE(h.has_volts_calibration());
    EXPECT_FALSE(h.volts_per_lsb().has_value());
    h.input_range_v = 0.5;
    ASSERT_TRUE(h.has_volts_calibration());
    EXPECT_DOUBLE_EQ(*h.volts_per_lsb(), 0.5 / 127.0);
}

TEST(sam_header, HelpersRequireFinitePositiveInputRange) {
    sam_header h(1, 1, 10, 1, 0, 1);
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        h.input_range_v = bad; // storing is allowed
        EXPECT_FALSE(h.has_volts_calibration());
        EXPECT_THROW((void)h.volts_per_lsb(), std::invalid_argument);
        EXPECT_THROW((void)h.counts_to_volts(1.0), std::invalid_argument);
        EXPECT_THROW((void)h.volts_to_counts(1.0), std::invalid_argument);
    }
    h.input_range_v = 0.5;
    EXPECT_TRUE(h.has_volts_calibration());
    h.gain_db = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)h.gain_linear(), std::invalid_argument);
}

TEST(sam_header, GainPolarityAndConversions) {
    sam_header h(1, 1, 10, 1, 0, 1);
    EXPECT_DOUBLE_EQ(h.gain_linear(), 1.0);
    EXPECT_EQ(h.polarity_sign(), 1);
    EXPECT_THROW((void)h.counts_to_volts(1.0), std::invalid_argument);
    EXPECT_THROW((void)h.volts_to_counts(1.0), std::invalid_argument);

    h.gain_db = 20.0;
    EXPECT_NEAR(h.gain_linear(), 10.0, 1e-12);
    h.gain_db = -6.0;
    EXPECT_NEAR(h.gain_linear(), std::pow(10.0, -0.3), 1e-12);

    h.polarity_positive = true;
    EXPECT_EQ(h.polarity_sign(), 1);
    h.polarity_positive = false;
    EXPECT_EQ(h.polarity_sign(), -1);

    h.input_range_v = 1.27;
    EXPECT_DOUBLE_EQ(h.counts_to_volts(127.0), 1.27);
    EXPECT_NEAR(h.counts_to_volts(-10.0), -0.1, 1e-12);
    EXPECT_NEAR(h.volts_to_counts(0.635), 63.5, 1e-9);
}
