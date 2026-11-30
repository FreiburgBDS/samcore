// nanobind bindings for SAMHeader.

#include "common.hpp"

namespace {

// Flat dict of the fixed fields plus the raw `extra` map (non-scalar extra
// values are kept as their pre-serialized JSON strings, matching the
// JSON representation of a header).
nb::object header_to_dict(const sam_header& h) {
    nb::dict d;
    d["scanspline"] = h.scanspline;
    d["nlines"] = h.nlines;
    d["interpolated"] = h.interpolated;
    d["scanlen"] = h.scanlen;
    d["samplerate"] = h.samplerate;
    d["tzero"] = h.tzero;
    d["quality"] = h.quality;
    d["resolution"] = h.resolution;
    d["mode"] = h.mode;
    d["transducer_in"] = h.transducer_in;
    d["transducer_through"] = h.transducer_through;
    d["cellid"] = h.cellid;
    d["downsample_factor"] = h.downsample_factor;
    // Optional fields appear only when set, mirroring the file layout.
    if (h.volts_per_lsb) d["volts_per_lsb"] = *h.volts_per_lsb;
    if (h.input_range_v) d["input_range_v"] = *h.input_range_v;
    if (h.adc_bits) d["adc_bits"] = *h.adc_bits;
    if (h.gain_db) d["gain_db"] = *h.gain_db;
    if (h.polarity_positive) d["polarity_positive"] = *h.polarity_positive;
    for (const auto& [k, v] : h.extra) {
        if (d.contains(k.c_str())) continue; // typed field wins
        if (std::holds_alternative<std::int64_t>(v)) {
            d[k.c_str()] = nb::cast(std::get<std::int64_t>(v));
        } else if (std::holds_alternative<double>(v)) {
            d[k.c_str()] = nb::cast(std::get<double>(v));
        } else if (std::holds_alternative<bool>(v)) {
            d[k.c_str()] = nb::cast(std::get<bool>(v));
        } else {
            d[k.c_str()] = nb::cast(std::get<std::string>(v));
        }
    }
    return d;
}

std::string header_json_str(const sam_header& h) {
    return nb::cast<std::string>(py_json_dumps(header_to_dict(h)));
}

} // namespace

void bind_header(nb::module_& m) {
    // SAMHeader

    nb::class_<sam_header>(m, "SAMHeader", nb::dynamic_attr(),
                           "Metadata describing a SAM acquisition: grid "
                                   "geometry, sampling, timing and acquisition "
                                   "settings.\n\n"
                                   "Attributes\n"
                                   "----------\n"
                                   "scanspline : int\n"
                                   "    Number of scans per line (grid columns).\n"
                                   "nlines : int\n"
                                   "    Number of scan lines (grid rows).\n"
                                   "scanlen : int\n"
                                   "    Length of each A-scan in samples.\n"
                                   "interpolated : bool\n"
                                   "    Whether the acquisition was interpolated.\n"
                                   "samplerate : float\n"
                                   "    Sampling rate in MHz.\n"
                                   "tzero : int\n"
                                   "    Time origin in ns.\n"
                                   "quality : bool\n"
                                   "    True for high acquisition quality, False "
                                   "for low quality.\n"
                                   "resolution : float\n"
                                   "    Lateral resolution in µm per pixel.\n"
                                   "mode : str\n"
                                   "    Scan mode, 'echo', 'through' or an "
                                   "empty string.\n"
                                   "transducer_in : str\n"
                                   "    Description of the input transducer.\n"
                                   "transducer_through : str\n"
                                   "    Description of the through transducer.\n"
                                   "cellid : str\n"
                                   "    Identifier of the scanned cell.\n"
                                   "downsample_factor : int\n"
                                   "    Factor by which the acquisition was "
                                   "downsampled.\n"
                                   "volts_per_lsb : float or None\n"
                                   "    Volts per int8 count of the stored "
                                   "signals; multiply ``data`` by it to get "
                                   "volts.\n"
                                   "input_range_v : float or None\n"
                                   "    ADC input range in V, as reported by "
                                   "the instrument.\n"
                                   "adc_bits : int or None\n"
                                   "    ADC resolution in bits.\n"
                                   "gain_db : float or None\n"
                                   "    Receiver gain in dB.\n"
                                   "polarity_positive : bool or None\n"
                                   "    Signal polarity; False means the "
                                   "stored signal is inverted.\n"
                                   "extra : dict\n"
                                   "    Additional metadata as key-value pairs.")
        .def(nb::init<>())
        .def("__init__",
             [](sam_header* h, std::int64_t scanspline, std::int64_t nlines,
                std::int64_t scanlen, double samplerate, std::int64_t tzero,
                double resolution, bool interpolated, bool quality,
                const std::string& mode, const std::string& transducer_in,
                const std::string& transducer_through,
                const std::string& cellid, std::int64_t downsample_factor,
                nb::object extra, std::optional<double> volts_per_lsb,
                std::optional<double> input_range_v,
                std::optional<std::int64_t> adc_bits,
                std::optional<double> gain_db,
                std::optional<bool> polarity_positive) {
                 new (h) sam_header(scanspline, nlines, scanlen, samplerate,
                                    tzero, resolution, interpolated, quality,
                                    mode, transducer_in, transducer_through,
                                    cellid, downsample_factor);
                 if (!extra.is_none()) {
                     h->extra = py_to_extra(extra);
                 }
                 h->volts_per_lsb = volts_per_lsb;
                 h->input_range_v = input_range_v;
                 h->adc_bits = adc_bits;
                 h->gain_db = gain_db;
                 h->polarity_positive = polarity_positive;
             },
             nb::arg("scanspline"), nb::arg("nlines"), nb::arg("scanlen"),
             nb::arg("samplerate"), nb::arg("tzero"), nb::arg("resolution"),
             nb::arg("interpolated") = false, nb::arg("quality") = true,
             nb::arg("mode") = "", nb::arg("transducer_in") = "",
             nb::arg("transducer_through") = "", nb::arg("cellid") = "",
             nb::arg("downsample_factor") = 1, nb::arg("extra") = nb::none(),
             nb::kw_only(), nb::arg("volts_per_lsb") = nb::none(),
             nb::arg("input_range_v") = nb::none(),
             nb::arg("adc_bits") = nb::none(), nb::arg("gain_db") = nb::none(),
             nb::arg("polarity_positive") = nb::none(),
             "Create a SAM header.\n\n"
                     "Parameters\n"
                     "----------\n"
                     "scanspline : int\n"
                     "    Number of scans per line (grid columns).\n"
                     "nlines : int\n"
                     "    Number of scan lines (grid rows).\n"
                     "scanlen : int\n"
                     "    Samples per A-scan.\n"
                     "samplerate : float\n"
                     "    Sampling rate in MHz.\n"
                     "tzero : int\n"
                     "    Time origin in ns.\n"
                     "resolution : float\n"
                     "    Lateral resolution in µm per pixel.\n"
                     "interpolated : bool, optional\n"
                     "    Whether the acquisition was interpolated.\n"
                     "quality : bool, optional\n"
                     "    Quality flag of the acquisition.\n"
                     "mode : str, optional\n"
                     "    Acquisition mode, 'echo', 'through' or ''.\n"
                     "transducer_in : str, optional\n"
                     "    Input transducer.\n"
                     "transducer_through : str, optional\n"
                     "    Through transducer.\n"
                     "cellid : str, optional\n"
                     "    Cell identifier.\n"
                     "downsample_factor : int, optional\n"
                     "    Downsampling factor applied to the acquisition.\n"
                     "extra : dict, optional\n"
                     "    Additional metadata as key-value pairs.\n"
                     "volts_per_lsb, input_range_v, adc_bits, gain_db, "
                     "polarity_positive : optional, "
                     "keyword-only\n"
                     "    Optional calibration/provenance fields; see the "
                     "class docstring.  None means unknown.")
        .def_rw("scanspline", &sam_header::scanspline,
                "Scans per line (grid columns).")
        .def_rw("nlines", &sam_header::nlines,
                "Number of lines (grid rows).")
        .def_rw("interpolated", &sam_header::interpolated,
                "Whether the acquisition was interpolated.")
        .def_rw("scanlen", &sam_header::scanlen,
                "Samples per A-scan.")
        .def_rw("samplerate", &sam_header::samplerate,
                "Sampling rate in MHz.")
        .def_rw("tzero", &sam_header::tzero,
                "Time origin in ns.")
        .def_rw("quality", &sam_header::quality,
                "Quality flag of the acquisition.")
        .def_rw("resolution", &sam_header::resolution,
                "Lateral resolution in µm per pixel.")
        .def_rw("mode", &sam_header::mode,
                "Acquisition mode.")
        .def_rw("transducer_in", &sam_header::transducer_in,
                "Input transducer.")
        .def_rw("transducer_through", &sam_header::transducer_through,
                "Through transducer.")
        .def_rw("cellid", &sam_header::cellid,
                "Cell identifier.")
        .def_rw("downsample_factor", &sam_header::downsample_factor,
                "Downsampling factor applied to the acquisition.")
        .def_rw("volts_per_lsb", &sam_header::volts_per_lsb, nb::arg().none(),
                "Volts per int8 count of the stored signals, or None.")
        .def_rw("input_range_v", &sam_header::input_range_v, nb::arg().none(),
                "ADC input range in V as reported by the instrument, or None.")
        .def_rw("adc_bits", &sam_header::adc_bits, nb::arg().none(),
                "ADC resolution in bits, or None.")
        .def_rw("gain_db", &sam_header::gain_db, nb::arg().none(),
                "Receiver gain in dB, or None.")
        .def_rw("polarity_positive", &sam_header::polarity_positive,
                nb::arg().none(),
                "Signal polarity (False: stored inverted), or None.")
        .def_prop_rw("extra",
                     [](sam_header& h) { return extra_to_py(h.extra); },
                     [](sam_header& h, nb::object v) { h.extra = py_to_extra(v); },
                     "Additional metadata as a dict.")
        .def("set_extra",
             [](sam_header& h, const std::string& key, nb::object value) {
                 nb::dict d;
                 d[key.c_str()] = value;
                 extra_map m = py_to_extra(d);
                 h.extra[key] = m.at(key);
             },
             nb::arg("key"), nb::arg("value"),
             "Set one extra metadata entry with explicit type coercion.\n\n"
                     "Scalars keep their Python type (int, float, bool, str); "
                     "lists and dicts are stored as JSON strings and decoded "
                     "back on read.  Unsupported types raise ValueError.")
        .def("to_json", [](const sam_header& h) { return header_to_dict(h); },
             nb::sig("def to_json(self) -> dict[str, object]"),
             "Serialize the header to a JSON-compatible dict.")
        .def("json_str", [](const sam_header& h) { return header_json_str(h); },
             "Serialize the header to a JSON string.")
        .def("time",
             [](const sam_header& h, std::int64_t start, std::int64_t end) {
                 return to_numpy(h.time(start, end));
             },
             nb::arg("start") = 0, nb::arg("end") = -1,
             nb::sig(
                 "def time(self, start: int = 0, end: int = -1) -> numpy.typing.NDArray[numpy.float64]"),
             "Time axis in ns for samples ``start``..``end`` "
             "(end-exclusive).\n\n"
                     "Parameters\n"
                     "----------\n"
                     "start : int, optional\n"
                     "    First sample index (inclusive).\n"
                     "end : int, optional\n"
                     "    Last sample index (exclusive); -1 means the full "
                     "scan length.\n\n"
                     "Returns\n"
                     "-------\n"
                     "numpy.ndarray\n"
                     "    Sample times in ns, "
                     "``tzero + (start + i) / samplerate * 1e3`` for "
                     "``i < end - start``.")
        .def("set_adc_calibration", &sam_header::set_adc_calibration,
             nb::arg("input_range_v"), nb::arg("adc_bits") = nb::none(),
             "Set ``input_range_v``, ``adc_bits`` and the derived "
             "``volts_per_lsb`` together.\n\n"
                     "``input_range_v`` is the ADC full-scale amplitude: the "
                     "stored int8 range [-127, 127] spans "
                     "[-input_range_v, +input_range_v] volts, so "
                     "``volts_per_lsb = input_range_v / 127``.  ``adc_bits`` "
                     "is provenance only (data requantised to int8 keeps the "
                     "same mapping).\n\n"
                     "Parameters\n"
                     "----------\n"
                     "input_range_v : float\n"
                     "    ADC full-scale amplitude in V; finite and positive.\n"
                     "adc_bits : int, optional\n"
                     "    ADC resolution in bits, in [1, 32].\n\n"
                     "Raises\n"
                     "------\n"
                     "ValueError\n"
                     "    For an invalid range or bit count.")
        .def("has_volts_calibration", &sam_header::has_volts_calibration,
             "Whether ``volts_per_lsb`` is set.")
        .def("validate_calibration", &sam_header::validate_calibration,
             "Check the set calibration fields.\n\n"
                     "Raises ValueError when ``volts_per_lsb`` or "
                     "``input_range_v`` is non-finite or not positive, "
                     "``adc_bits`` is outside [1, 32], ``gain_db`` is "
                     "non-finite, or ``volts_per_lsb`` differs from "
                     "``input_range_v / 127`` by more than 1e-6 (relative).  "
                     "Unset fields are not checked.  ``write_h5sam`` calls "
                     "this before writing.")
        .def("gain_linear", &sam_header::gain_linear,
             "Linear receiver gain ``10**(gain_db / 20)``; 1.0 when "
             "``gain_db`` is None.")
        .def("polarity_sign", &sam_header::polarity_sign,
             "-1 when the stored signal is inverted "
             "(``polarity_positive is False``), otherwise +1 (positive or "
             "unknown).")
        .def("counts_to_volts", &sam_header::counts_to_volts,
             nb::arg("counts"),
             "Convert int8 counts to volts (``counts * volts_per_lsb``).\n\n"
                     "Pure amplitude scaling without polarity or gain "
                     "correction.  Raises ValueError when ``volts_per_lsb`` "
                     "is None.")
        .def("volts_to_counts", &sam_header::volts_to_counts,
             nb::arg("volts"),
             "Convert volts to int8 counts (``volts / volts_per_lsb``).\n\n"
                     "Useful to express a volt threshold as the fraction of "
                     "127 expected by ``align_zgate`` and ``xgate``.  Raises "
                     "ValueError when ``volts_per_lsb`` is None.")
        .def("copy", [](const sam_header& h) { return h; },
             "Return a copy of the header.")
        .def("__str__", [](const sam_header& h) { return header_json_str(h); },
             "JSON string representation of the header.")
        .def("__hash__", &sam_header::hash,
             "Stable hash of the header.")
        .def("__eq__",
             [](const sam_header& h, nb::object o) {
                 if (!nb::isinstance<sam_header>(o)) return false;
                 return h == nb::cast<const sam_header&>(o);
             },
             "Compare two headers for equality.");

}
