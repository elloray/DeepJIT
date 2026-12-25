#include <pybind11/stl.h>
#include <deep_jit/backend/coreai/backend.hpp>

namespace py = pybind11;
using Jit = deep_jit::Runtime<deep_jit::CoreAI>;
using Kernel = Jit::Kernel;

#ifdef DJ_COREAI_WITH_CACHE
extern "C" int32_t deep_jit_invalidate_ane_specialization(const char* path);
#endif

PYBIND11_MODULE(_deep_jit_coreai, m) {
#ifdef DJ_COREAI_WITH_CACHE
    m.def("_invalidate_ane_specialization", [](const std::string& path) {
        return deep_jit_invalidate_ane_specialization(path.c_str());
    }, py::call_guard<py::gil_scoped_release>());
#endif

    py::class_<Kernel, std::shared_ptr<Kernel>>(m, "Kernel")
        .def_property_readonly("path", [](Kernel& k) { return k.path.string(); })
        .def_property_readonly("_executable", [](Kernel& k) { return *k.executable; })
        .def_property_readonly("recovered", [](Kernel& k) { return k.executable->attr("recovered"); })
        .def_property_readonly("device", [](Kernel& k) { return k.executable->attr("device"); });

    // Python serializes compilation per instance. Draining dry-run workers
    // must release the GIL, because those workers can still be authoring.
    py::class_<Jit>(m, "Runtime", py::release_gil_before_calling_cpp_dtor())
        .def(py::init([](std::string root, std::string prefix, std::string signature, std::string device) {
            auto jit = std::make_unique<Jit>(deep_jit::Config(root, prefix, signature));
            if (!device.empty())
                jit->backend.device.preference = device;
            jit->device = jit->backend.device;
            return jit;
        }))
        .def_property_readonly("compiler_info", [](Jit& jit) { return jit.backend.compiler_info.version; })
        .def("compile", [](Jit& jit, const std::string& source, py::object builder,
                           std::optional<std::string> flags, bool load, const std::string& extra) -> py::tuple {
            Jit::CompilerOptions opts{flags, deep_jit::coreai::retain(std::move(builder))};
            if (!load) {
                const auto dir = jit.compile_without_load("coreai", source, opts, extra);
                deep_jit::coreai::bridge().attr("verify")(dir.string(), jit.backend.compiler_info.version);
                return py::make_tuple(dir.string(), false);
            }
            const auto before = jit.mem_cache.cache.size();
            auto kernel = jit.compile("coreai", source, opts, extra);
            return py::make_tuple(kernel, kernel && jit.mem_cache.cache.size() == before);
        })
        .def("load", [](Jit& jit, const std::string& dir) {
            return jit.backend.load(dir, jit.env, jit.disk_cache);
        })
        .def("launch", [](Jit& jit, const std::shared_ptr<Kernel>& kernel,
                          const std::optional<std::string>& entry, const py::dict& inputs,
                          const py::object& state) {
            py::object result = py::none();
            jit.launch(kernel, {entry}, inputs, state, &result);
            return result;
        });
}
