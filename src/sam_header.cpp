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

void check_positive(double v, const char* name) {
    if (!is_finite(v) || !(v > 0.0)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be finite and positive.");
    }
}

void check_adc_bits(std::int64_t bits) {
    if (bits < 1 || bits > 32) {
        throw std::invalid_argument("adc_bits must be in [1, 32].");
    }
}

double require_volts_per_lsb(const std::optional<double>& v) {
    if (!v) {
        throw std::invalid_argument(
            "Header has no volts_per_lsb calibration.");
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

void sam_header::set_adc_calibration(double range_v,
                                     std::optional<std::int64_t> bits) {
    check_positive(range_v, "input_range_v");
    if (bits) check_adc_bits(*bits);
    input_range_v = range_v;
    adc_bits = bits;
    volts_per_lsb = range_v / static_cast<double>(full_scale);
}

void sam_header::validate_calibration() const {
    if (volts_per_lsb) check_positive(*volts_per_lsb, "volts_per_lsb");
    if (input_range_v) check_positive(*input_range_v, "input_range_v");
    if (adc_bits) check_adc_bits(*adc_bits);
    if (gain_db && !is_finite(*gain_db)) {
        throw std::invalid_argument("gain_db must be finite.");
    }
    if (volts_per_lsb && input_range_v) {
        const double expected =
            *input_range_v / static_cast<double>(full_scale);
        if (std::abs(*volts_per_lsb - expected) > 1e-6 * expected) {
            throw std::invalid_argument(
                "volts_per_lsb (" + std::to_string(*volts_per_lsb) +
                ") is inconsistent with input_range_v / " +
                std::to_string(full_scale) + " (" + std::to_string(expected) +
                "); use set_adc_calibration().");
        }
    }
}

double sam_header::gain_linear() const {
    return gain_db ? std::pow(10.0, *gain_db / 20.0) : 1.0;
}

double sam_header::counts_to_volts(double counts) const {
    return counts * require_volts_per_lsb(volts_per_lsb);
}

double sam_header::volts_to_counts(double volts) const {
    return volts / require_volts_per_lsb(volts_per_lsb);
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
           volts_per_lsb == o.volts_per_lsb &&
           input_range_v == o.input_range_v && adc_bits == o.adc_bits &&
           gain_db == o.gain_db && polarity_positive == o.polarity_positive &&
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
    mix(std::hash<std::optional<double>>{}(volts_per_lsb));
    mix(std::hash<std::optional<double>>{}(input_range_v));
    mix(std::hash<std::optional<std::int64_t>>{}(adc_bits));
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
