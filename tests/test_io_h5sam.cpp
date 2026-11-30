#include <gtest/gtest.h>

#include <filesystem>

#include <H5Cpp.h>

#include <samcore/sam_scan.hpp>

namespace {

std::filesystem::path data_dir() {
    return std::filesystem::path(SAMCORE_TEST_DATA_DIR);
}

std::filesystem::path h5sam_path() { return data_dir() / "testdata.h5sam"; }

std::filesystem::path tmp_file(const std::string& name) {
    std::filesystem::path dir = std::filesystem::temp_directory_path();
    return dir / name;
}

} // namespace

using samcore::sam_scan;

TEST(io_h5sam, ReadLegacyFile) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto h = sam_scan::from_file(h5sam_path());
    EXPECT_EQ(h.data().rows(),
              static_cast<size_t>(h.header().nlines * h.header().scanspline));
    EXPECT_EQ(h.data().cols(), static_cast<size_t>(h.header().scanlen));
    EXPECT_GT(h.header().samplerate, 0.0);
    EXPECT_EQ(h.samlabels().labels().size(), h.data().rows());
}

TEST(io_h5sam, SampleTestdataHasStarts) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto h = sam_scan::from_file(h5sam_path());
    ASSERT_TRUE(h.starts().has_value());
    EXPECT_EQ(h.starts()->size(), h.data().rows());
    for (const auto s : *h.starts()) {
        if (s != -1) {
            EXPECT_GE(s, 0);
            EXPECT_LT(s, static_cast<std::int32_t>(h.scanlen()));
        }
    }
}

TEST(io_h5sam, RoundTripPreservesEverything) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto h = sam_scan::from_file(h5sam_path());

    const std::filesystem::path out = tmp_file("samcore_roundtrip.h5sam");
    h.to_h5sam(out);
    auto h2 = sam_scan::from_file(out);

    EXPECT_EQ(h2.data(), h.data());
    EXPECT_EQ(h2.header().scanlen, h.header().scanlen);
    EXPECT_EQ(h2.header().nlines, h.header().nlines);
    EXPECT_EQ(h2.header().scanspline, h.header().scanspline);
    EXPECT_EQ(h2.samlabels().labels(), h.samlabels().labels());
    EXPECT_EQ(h2.samlabels().label_names(), h.samlabels().label_names());
    std::filesystem::remove(out);
}

TEST(io_h5sam, RoundTripWithStarts) {
    // Round-trip per-scan starts through .h5sam using a scan built in
    // memory (the bundled sample testdata also carries starts, see
    // SampleTestdataHasStarts).
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    samcore::array2d<std::int8_t> data(12, 128);
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>((i + j) % 100 - 50);
        }
    }
    std::vector<std::int32_t> starts = {0, 5, -1, 3, 2, 1, 0, 7, -1, 2, 3, 4};
    auto h = samcore::sam_scan::from_data(data, header, starts);

    const std::filesystem::path out = tmp_file("samcore_roundtrip_starts.h5sam");
    h.to_h5sam(out);
    auto h2 = sam_scan::from_file(out);
    ASSERT_TRUE(h2.starts().has_value());
    EXPECT_EQ(*h2.starts(), starts);
    EXPECT_EQ(h2.data(), data);
    std::filesystem::remove(out);
}

TEST(io_h5sam, WriteThenReadBackFromScratch) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5, false,
                               true, "echo", "t1", "t2", "cell", 1,
                               {{"extra_key", "extra_value"}});
    samcore::array2d<std::int8_t> data(12, 128);
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>(
                static_cast<int>((i * 3 + j) % 100) - 50);
        }
    }
    samcore::sam_labels labels(
        std::vector<std::int8_t>{0, 1, -1, 2, 0, 1, 0, 2, -1, 0, 1, 1},
        {"healthy", "defect_a", "defect_b"});
    std::optional<std::vector<std::int32_t>> starts =
        std::vector<std::int32_t>{0, 5, -1, 3, 2, 1, 0, 7, -1, 2, 3, 4};

    auto scan = samcore::sam_scan::from_data(data, header, starts, labels);
    const std::filesystem::path out = tmp_file("samcore_scratch.h5sam");
    scan.to_h5sam(out);

    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(loaded.data(), data);
    EXPECT_EQ(loaded.header().scanlen, header.scanlen);
    EXPECT_EQ(loaded.header().samplerate, header.samplerate);
    EXPECT_EQ(loaded.samlabels().labels(), labels.labels());
    EXPECT_EQ(loaded.samlabels().label_names(), labels.label_names());
    EXPECT_EQ(std::get<std::string>(loaded.header().extra.at("extra_key")),
              "extra_value");
    ASSERT_TRUE(loaded.starts().has_value());
    EXPECT_EQ(*loaded.starts(), *starts);
    std::filesystem::remove(out);
}

TEST(io_h5sam, ExtraAttrsRoundTrip) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    header.extra["gain"] = std::int64_t{3};
    header.extra["water_temp_c"] = 6.5;
    header.extra["calibrated"] = std::string("[true, false]");
    samcore::array2d<std::int8_t> data(12, 128);
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>((i + j) % 100 - 50);
        }
    }
    auto scan = samcore::sam_scan::from_data(data, header);
    const std::filesystem::path out = tmp_file("samcore_extra_attrs.h5sam");
    scan.to_h5sam(out);
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(std::get<std::int64_t>(loaded.header().extra.at("gain")), 3);
    EXPECT_DOUBLE_EQ(std::get<double>(loaded.header().extra.at("water_temp_c")), 6.5);
    EXPECT_EQ(std::get<std::string>(loaded.header().extra.at("calibrated")),
              "[true, false]");
    std::filesystem::remove(out);
}

namespace {
samcore::array2d<std::int8_t> small_data() {
    samcore::array2d<std::int8_t> data(12, 128);
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>((i + j) % 100 - 50);
        }
    }
    return data;
}
} // namespace

TEST(io_h5sam, OptionalCalibrationFieldsRoundTrip) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    header.volts_per_lsb = 0.5 / 127.0;
    header.input_range_v = 0.5;
    header.adc_bits = 8;
    header.gain_db = 15.0;
    header.polarity_positive = false;
    auto scan = samcore::sam_scan::from_data(small_data(), header);
    const std::filesystem::path out = tmp_file("samcore_calib_attrs.h5sam");
    scan.to_h5sam(out);
    auto loaded = samcore::sam_scan::from_file(out);
    const auto& h = loaded.header();
    ASSERT_TRUE(h.volts_per_lsb.has_value());
    EXPECT_DOUBLE_EQ(*h.volts_per_lsb, 0.5 / 127.0);
    EXPECT_EQ(h.input_range_v, std::optional<double>(0.5));
    EXPECT_EQ(h.adc_bits, std::optional<std::int64_t>(8));
    EXPECT_EQ(h.gain_db, std::optional<double>(15.0));
    EXPECT_EQ(h.polarity_positive, std::optional<bool>(false));
    EXPECT_TRUE(h.extra.empty());
    EXPECT_EQ(h, header);
    std::filesystem::remove(out);
}

TEST(io_h5sam, OptionalFieldsAbsentStayUnset) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    auto scan = samcore::sam_scan::from_data(small_data(), header);
    const std::filesystem::path out = tmp_file("samcore_calib_absent.h5sam");
    scan.to_h5sam(out);
    {
        H5::H5File f(out.string(), H5F_ACC_RDONLY);
        H5::Group g = f.openGroup("header");
        EXPECT_FALSE(g.attrExists("volts_per_lsb"));
        EXPECT_FALSE(g.attrExists("gain_db"));
        EXPECT_FALSE(g.attrExists("polarity_positive"));
    }
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_FALSE(loaded.header().volts_per_lsb.has_value());
    EXPECT_FALSE(loaded.header().input_range_v.has_value());
    EXPECT_FALSE(loaded.header().adc_bits.has_value());
    EXPECT_FALSE(loaded.header().gain_db.has_value());
    EXPECT_FALSE(loaded.header().polarity_positive.has_value());
    std::filesystem::remove(out);
}

TEST(io_h5sam, OptionalFieldFromExtraIsPromotedAndWrongTypeKept) {
    // Files written before the typed fields existed carried these names as
    // plain extras; numeric values are promoted, mistyped ones stay in extra.
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    header.extra["gain_db"] = 6.5;
    header.extra["adc_bits"] = std::string("eight");
    auto scan = samcore::sam_scan::from_data(small_data(), header);
    const std::filesystem::path out = tmp_file("samcore_calib_promote.h5sam");
    scan.to_h5sam(out);
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(loaded.header().gain_db, std::optional<double>(6.5));
    EXPECT_EQ(loaded.header().extra.count("gain_db"), 0u);
    EXPECT_FALSE(loaded.header().adc_bits.has_value());
    EXPECT_EQ(std::get<std::string>(loaded.header().extra.at("adc_bits")), "eight");
    std::filesystem::remove(out);
}

TEST(io_h5sam, TypedFieldWinsOverSameNamedExtra) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    header.gain_db = 20.0;
    header.extra["gain_db"] = 1.0;
    auto scan = samcore::sam_scan::from_data(small_data(), header);
    const std::filesystem::path out = tmp_file("samcore_calib_clash.h5sam");
    ASSERT_NO_THROW(scan.to_h5sam(out));
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(loaded.header().gain_db, std::optional<double>(20.0));
    std::filesystem::remove(out);
}

TEST(io_h5sam, PartialRowRead) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto h = sam_scan::from_file(h5sam_path());
    const auto rows = samcore::io::read_h5sam_rows(h5sam_path(), 0, 4);
    EXPECT_EQ(rows.rows(), 4);
    EXPECT_EQ(rows.cols(), h.data().cols());
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(rows[i][0], h.data()[i][0]);
    }
}


TEST(io_h5sam, WriteNonOwningView) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    std::vector<std::int8_t> ext(12 * 128);
    for (size_t i = 0; i < ext.size(); ++i) {
        ext[i] = static_cast<std::int8_t>(static_cast<int>(i % 100) - 50);
    }
    samcore::array2d<std::int8_t> view(ext.data(), 12, 128,
                                       samcore::non_owning);
    samcore::sam_labels labels = samcore::sam_labels::create_unlabeled(12);

    const std::filesystem::path out = tmp_file("samcore_view.h5sam");
    samcore::io::write_h5sam(out, view, header, labels, std::nullopt);

    auto loaded = sam_scan::from_file(out);
    ASSERT_EQ(loaded.data().rows(), 12);
    ASSERT_EQ(loaded.data().cols(), 128);
    EXPECT_EQ(loaded.data()[5][7], ext[5 * 128 + 7]);
    samcore::array2d<std::int8_t> expected(view); // materialized copy
    EXPECT_EQ(loaded.data(), expected);
    std::filesystem::remove(out);
}

TEST(io_h5sam, LazyLoad) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    // lazy mode: metadata available without loading the data
    samcore::sam_scan lazy = samcore::sam_scan::from_file(h5sam_path(), true);
    EXPECT_FALSE(lazy.loaded());
    EXPECT_FALSE(lazy.materialized());
    EXPECT_EQ(lazy.backing(), "lazy");
    EXPECT_EQ(lazy.num_scans(),
              static_cast<size_t>(lazy.header().nlines * lazy.header().scanspline));
    EXPECT_EQ(lazy.scanlen(), static_cast<size_t>(lazy.header().scanlen));
    EXPECT_EQ(lazy.samlabels().labels().size(), lazy.num_scans());

    // accessing data materializes it
    auto& d = lazy.data();
    EXPECT_TRUE(lazy.loaded());
    EXPECT_EQ(lazy.backing(), "eager");
    (void)d;

    // results identical to an eager load
    auto eager = samcore::sam_scan::from_file(h5sam_path());
    EXPECT_EQ(lazy.data(), eager.data());
    EXPECT_EQ(lazy.header(), eager.header());
    EXPECT_EQ(lazy.samlabels().labels(), eager.samlabels().labels());
}

TEST(io_h5sam, LazyPagedRowReads) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto eager = sam_scan::from_file(h5sam_path());
    auto lazy = sam_scan::from_file(h5sam_path(), true);
    ASSERT_FALSE(lazy.loaded());
    EXPECT_EQ(lazy.blocks_read(), 0u);

    const auto row = [&](size_t i) {
        return std::vector<std::int8_t>(eager.data()[i].begin(),
                                        eager.data()[i].end());
    };

    // Single-row reads match the eager data and never materialize.
    EXPECT_EQ(lazy.read_row(3), row(3));
    EXPECT_FALSE(lazy.loaded());
    EXPECT_GE(lazy.blocks_read(), 1u);

    // Repeated access to the same row reuses the decoded block.
    const size_t after_first = lazy.blocks_read();
    EXPECT_EQ(lazy.read_row(3), row(3));
    EXPECT_EQ(lazy.read_row(3), row(3));
    EXPECT_EQ(lazy.blocks_read(), after_first);

    // Consecutive range.
    auto rows = lazy.read_rows(0, 4);
    ASSERT_EQ(rows.rows(), 4u);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(std::vector<std::int8_t>(rows[i].begin(), rows[i].end()),
                  row(i));
    }

    // Arbitrary rows, including one from a far-away block.
    const std::vector<std::int64_t> idx{0, 7, 2,
                                        static_cast<std::int64_t>(
                                            lazy.num_scans() - 1)};
    auto sel = lazy.read_selected(idx);
    ASSERT_EQ(sel.rows(), idx.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        EXPECT_EQ(std::vector<std::int8_t>(sel[i].begin(), sel[i].end()),
                  row(static_cast<size_t>(idx[i])));
    }
    EXPECT_FALSE(lazy.loaded());

    // Read accounting: the few distinct blocks touched so far bound the
    // number of disk decodes (no per-row re-reads).
    EXPECT_LE(lazy.blocks_read(), 4u);

    // Empty selection: correct width, no extra reads.
    const size_t before_empty = lazy.blocks_read();
    auto none = lazy.read_selected({});
    EXPECT_EQ(none.rows(), 0u);
    EXPECT_EQ(none.cols(), lazy.scanlen());
    EXPECT_EQ(lazy.blocks_read(), before_empty);

    // Bounds checks.
    EXPECT_THROW(lazy.read_row(lazy.num_scans()), std::out_of_range);
    EXPECT_THROW(lazy.read_rows(lazy.num_scans() - 1, 2), std::out_of_range);
    EXPECT_THROW(lazy.read_selected({static_cast<std::int64_t>(
                     lazy.num_scans())}),
                 std::out_of_range);
}

TEST(io_h5sam, LazyImageReductionsStream) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto eager = sam_scan::from_file(h5sam_path());
    auto lazy = sam_scan::from_file(h5sam_path(), true);
    ASSERT_FALSE(lazy.loaded());

    const auto emax = eager.image_max();
    const auto eabs = eager.image_absmax();
    const auto epow = eager.image_power();

    EXPECT_EQ(lazy.image_max(), emax);
    EXPECT_EQ(lazy.image_absmax(), eabs);
    EXPECT_EQ(lazy.image_power(), epow);
    // Streaming reductions never materialize the cube.
    EXPECT_FALSE(lazy.loaded());
    EXPECT_EQ(lazy.backing(), "lazy");
}

TEST(io_h5sam, EagerRowReadsCopy) {
    if (!std::filesystem::exists(h5sam_path())) GTEST_SKIP() << "no h5sam testdata";
    auto eager = sam_scan::from_file(h5sam_path());
    ASSERT_TRUE(eager.loaded());
    EXPECT_EQ(eager.backing(), "eager");
    EXPECT_EQ(eager.blocks_read(), 0u);
    EXPECT_EQ(eager.read_row(1),
              std::vector<std::int8_t>(eager.data()[1].begin(),
                                       eager.data()[1].end()));
    auto rows = eager.read_rows(1, 2);
    ASSERT_EQ(rows.rows(), 2u);
    EXPECT_EQ(std::vector<std::int8_t>(rows[0].begin(), rows[0].end()),
              std::vector<std::int8_t>(eager.data()[1].begin(),
                                       eager.data()[1].end()));
    EXPECT_THROW(eager.read_row(eager.num_scans()), std::out_of_range);
}

TEST(io_h5sam, FormatVersionAttributes) {
    samcore::sam_header header(4, 3, 128, 50.0, 10, 2.5);
    samcore::array2d<std::int8_t> data(12, 128);
    for (size_t i = 0; i < data.rows(); ++i) {
        for (size_t j = 0; j < data.cols(); ++j) {
            data[i][j] = static_cast<std::int8_t>((i + j) % 100 - 50);
        }
    }
    auto scan = samcore::sam_scan::from_data(data, header);
    const std::filesystem::path out = tmp_file("samcore_version.h5sam");
    scan.to_h5sam(out);

    {
        H5::H5File f(out.string(), H5F_ACC_RDONLY);
        ASSERT_TRUE(f.attrExists("samcore_format_version"));
        std::int64_t v = 0;
        f.openAttribute("samcore_format_version")
            .read(H5::PredType::NATIVE_INT64, &v);
        EXPECT_EQ(v, 1);
        EXPECT_TRUE(f.attrExists("samcore_version"));
    }

    // A file from a newer library warns but still loads: format changes are
    // expected to be additive, so a higher version is not a hard error.
    {
        H5::H5File rw(out.string(), H5F_ACC_RDWR);
        H5::Attribute a = rw.openAttribute("samcore_format_version");
        const std::int64_t future = 999;
        a.write(H5::PredType::NATIVE_INT64, &future);
    }
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(loaded.data(), data);
    auto lazy = samcore::sam_scan::from_file(out, true);
    EXPECT_EQ(lazy.data(), data);
    std::filesystem::remove(out);
}

TEST(io_h5sam, WriteRejectsInconsistentCalibration) {
    samcore::sam_header header(2, 2, 16, 50.0, 0, 1.0);
    header.volts_per_lsb = 0.01;
    header.input_range_v = 0.5; // 0.5 / 127 != 0.01
    samcore::array2d<std::int8_t> data(4, 16);
    auto scan = samcore::sam_scan::from_data(data, header);
    const std::filesystem::path out = tmp_file("samcore_bad_calib.h5sam");
    std::filesystem::remove(out);
    EXPECT_THROW(scan.to_h5sam(out), std::invalid_argument);
    // Validation runs before the target file is created/truncated.
    EXPECT_FALSE(std::filesystem::exists(out));

    scan.header().set_adc_calibration(0.5, 8);
    scan.to_h5sam(out);
    auto loaded = samcore::sam_scan::from_file(out);
    EXPECT_EQ(loaded.header(), scan.header());
    std::filesystem::remove(out);
}
