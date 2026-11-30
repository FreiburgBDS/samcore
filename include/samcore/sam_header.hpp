#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace samcore {

// Extra header metadata values.  Anything that is not a scalar is stored
// as its JSON encoding (non-scalar `extra` values are
// json.dumps'ed and json.loads'ed on read).
using extra_value = std::variant<std::int64_t, double, bool, std::string>;
using extra_map = std::map<std::string, extra_value>;

// Generalized header for a SAM scan.
class sam_header {
public:
    sam_header() = default;

    sam_header(std::int64_t scanspline, std::int64_t nlines,
               std::int64_t scanlen, double samplerate, std::int64_t tzero,
               double resolution, bool interpolated = false,
               bool quality = true, std::string mode = {},
               std::string transducer_in = {}, std::string transducer_through = {},
               std::string cellid = {}, std::int64_t downsample_factor = 1,
               extra_map extra = {});

    // Time axis in ns for samples [start, end):
    // t[i] = tzero + (start + i) / samplerate * 1e3 for
    // i in [0, end - start).  `end` is exclusive; end < start (e.g. the
    // default -1) means the full scanlen.
    [[nodiscard]] std::vector<double> time(std::int64_t start = 0,
                                           std::int64_t end = -1) const;

    [[nodiscard]] bool operator==(const sam_header& o) const;
    [[nodiscard]] bool operator!=(const sam_header& o) const { return !(*this == o); }

    // ADC calibration helpers.
    //
    // Convention: `input_range_v` is the ADC full-scale amplitude, i.e. the
    // stored int8 range [-full_scale, full_scale] spans
    // [-input_range_v, +input_range_v] volts, so
    // volts_per_lsb == input_range_v / full_scale.  When the instrument
    // digitised with more than 8 bits and the data was requantised to int8,
    // this still holds; `adc_bits` is provenance only.

    // Set input_range_v, adc_bits and the derived volts_per_lsb in one go.
    // Throws std::invalid_argument for a non-finite or non-positive range
    // or adc_bits outside [1, 32].
    void set_adc_calibration(double input_range_v,
                             std::optional<std::int64_t> adc_bits = std::nullopt);

    [[nodiscard]] bool has_volts_calibration() const noexcept {
        return volts_per_lsb.has_value();
    }

    // Throws std::invalid_argument when a set calibration field is invalid:
    // volts_per_lsb / input_range_v non-finite or <= 0, adc_bits outside
    // [1, 32], gain_db non-finite, or volts_per_lsb and
    // input_range_v / full_scale disagreeing by more than 1e-6 (relative).
    // Unset fields are not checked.  Called by write_h5sam().
    void validate_calibration() const;

    // Linear receiver gain 10^(gain_db / 20); 1.0 when gain_db is unset.
    [[nodiscard]] double gain_linear() const;

    // -1 when the stored signal is inverted (polarity_positive == false),
    // +1 otherwise (positive or unknown).
    [[nodiscard]] int polarity_sign() const noexcept {
        return (polarity_positive && !*polarity_positive) ? -1 : 1;
    }

    // Pure amplitude scaling between int8 counts and volts (no polarity or
    // gain correction), e.g. to express a volt threshold as the
    // full_scale fraction expected by align_zgate() / xgate().  Throws
    // std::invalid_argument when volts_per_lsb is unset.
    [[nodiscard]] double counts_to_volts(double counts) const;
    [[nodiscard]] double volts_to_counts(double volts) const;

    // Deterministic content hash (equal headers hash equal).  NOTE: not
    // byte-identical to a JSON-based hash; hash values are never persisted.
    [[nodiscard]] size_t hash() const;

    // Acquisition metadata.  Units follow the package convention:
    // samplerate in MHz, tzero in ns, resolution in µm per pixel.
    std::int64_t scanspline = 0; // scans per line
    std::int64_t nlines = 0;     // scan lines
    std::int64_t scanlen = 0;    // samples per A-scan
    double samplerate = 0.0;     // MHz
    std::int64_t tzero = 0;      // ns; time of sample 0
    double resolution = 0.0;     // µm per pixel (lateral)
    bool interpolated = false;
    bool quality = true;
    std::string mode;
    std::string transducer_in;
    std::string transducer_through;
    std::string cellid;
    std::int64_t downsample_factor = 1;

    // Optional acquisition calibration.  Unset (nullopt)
    // means unknown; unset fields are omitted from the file and from
    // to_json().  Set them at conversion time from the instrument export.
    std::optional<double> volts_per_lsb;     // V per int8 count of `data`
    std::optional<double> input_range_v;     // ADC input range as reported, V
    std::optional<std::int64_t> adc_bits;    // ADC resolution, bits
    std::optional<double> gain_db;           // receiver gain, dB
    std::optional<bool> polarity_positive;   // false: signal stored inverted

    extra_map extra;
};

} // namespace samcore
