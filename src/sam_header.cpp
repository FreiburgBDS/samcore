#include <samcore/sam_header.hpp>

#include <samcore/constants.hpp>

#include <bit>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace samcore {

namespace {

// Finiteness test that survives -ffast-math (which lets the compiler fold
// std::isfinite to true): inspect the IEEE-754 exponent bits directly.
bool is_finite(double v) noexcept {
    constexpr std::uint64_t exp_mask = 0x7ff0000000000000ULL;
    return (std::bit_cast<std::uint64_t>(v) & exp_mask) != exp_mask;
}

bool is_finite_positive(double v) noexcept {
    return is_finite(v) && v > 0.0;
}

double require_volts_per_lsb(const std::optional<double>& v) {
    if (!v) {
        throw std::invalid_argument(
            "Header has no input_range_v calibration.");
    }
    return *v;
}

} // namespace

sam_header::sam_header(std::int64_t scanspline, std::int64_t nlines,
                       std::int64_t scanlen, double samplerate,
                       std::int64_t tzero, double resolution,
                       bool interpolated, bool quality, std::string mode,
                       std::string transducer_in, std::string transducer_through,
                       std::string cellid, std::int64_t downsample_factor,
                       extra_map extra)
    : scanspline(scanspline), nlines(nlines),
      scanlen(scanlen), samplerate(samplerate), tzero(tzero),
      resolution(resolution), interpolated(interpolated), quality(quality),
      mode(std::move(mode)), transducer_in(std::move(transducer_in)),
      transducer_through(std::move(transducer_through)),
      cellid(std::move(cellid)), downsample_factor(downsample_factor),
      extra(std::move(extra)) {}

std::vector<double> sam_header::time(std::int64_t start,
                                     std::int64_t end) const {
    if (end < start) end = scanlen;
    const std::int64_t num = end - start;
    if (num <= 0) return {};
    // End-exclusive sample times: t[i] = tzero + (start + i) * spacing.
    const double spacing = 1.0 / samplerate * 1e3;
    std::vector<double> out(static_cast<size_t>(num));
    for (std::int64_t i = 0; i < num; ++i) {
        out[static_cast<size_t>(i)] =
            tzero + static_cast<double>(start + i) * spacing;
    }
    return out;
}

std::optional<double> sam_header::volts_per_lsb() const {
    if (!input_range_v) return std::nullopt;
    if (!is_finite_positive(*input_range_v)) {
        throw std::invalid_argument(
            "input_range_v must be finite and positive (got " +
            std::to_string(*input_range_v) + ").");
    }
    return *input_range_v / static_cast<double>(full_scale);
}

bool sam_header::has_volts_calibration() const noexcept {
    return input_range_v && is_finite_positive(*input_range_v);
}

double sam_header::gain_linear() const {
    if (!gain_db) return 1.0;
    if (!is_finite(*gain_db)) {
        throw std::invalid_argument("gain_db must be finite.");
    }
    return std::pow(10.0, *gain_db / 20.0);
}

double sam_header::counts_to_volts(double counts) const {
    return counts * require_volts_per_lsb(volts_per_lsb());
}

double sam_header::volts_to_counts(double volts) const {
    return volts / require_volts_per_lsb(volts_per_lsb());
}

bool sam_header::operator==(const sam_header& o) const {
    return scanspline == o.scanspline &&
           nlines == o.nlines && scanlen == o.scanlen &&
           samplerate == o.samplerate && tzero == o.tzero &&
           resolution == o.resolution && interpolated == o.interpolated &&
           quality == o.quality && mode == o.mode &&
           transducer_in == o.transducer_in &&
           transducer_through == o.transducer_through &&
           cellid == o.cellid && downsample_factor == o.downsample_factor &&
           input_range_v == o.input_range_v && gain_db == o.gain_db && polarity_positive == o.polarity_positive &&
           extra == o.extra;
}

size_t sam_header::hash() const {
    size_t h = 0;
    auto mix = [&h](size_t x) { h ^= x + 0x9e3779b9 + (h << 6) + (h >> 2); };
    mix(std::hash<std::int64_t>{}(scanspline));
    mix(std::hash<std::int64_t>{}(nlines));
    mix(std::hash<std::int64_t>{}(scanlen));
    mix(std::hash<double>{}(samplerate));
    mix(std::hash<std::int64_t>{}(tzero));
    mix(std::hash<double>{}(resolution));
    mix(std::hash<bool>{}(interpolated));
    mix(std::hash<bool>{}(quality));
    mix(std::hash<std::string>{}(mode));
    mix(std::hash<std::string>{}(transducer_in));
    mix(std::hash<std::string>{}(transducer_through));
    mix(std::hash<std::string>{}(cellid));
    mix(std::hash<std::int64_t>{}(downsample_factor));
    // std::hash<std::optional<T>> hashes nullopt distinctly from values.
    mix(std::hash<std::optional<double>>{}(input_range_v));
    mix(std::hash<std::optional<double>>{}(gain_db));
    mix(std::hash<std::optional<bool>>{}(polarity_positive));
    for (const auto& [key, value] : extra) {
        mix(std::hash<std::string>{}(key));
        std::visit(
            [&](const auto& v) {
                mix(std::hash<std::decay_t<decltype(v)>>{}(v));
            },
            value);
    }
    return h;
}

} // namespace samcore
