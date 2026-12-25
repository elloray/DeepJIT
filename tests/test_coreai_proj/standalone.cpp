// Exercise the native ABI alone or with application-supplied exports.
#include <array>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <deep_jit/backend/coreai/backend.hpp>

namespace ca = deep_jit::coreai;
using Jit = deep_jit::Runtime<deep_jit::CoreAI>;
using Vector = std::array<float, 4>;

static ca::Tensor filled(float x) {
    Vector data{x, x, x, x};
    return ca::Tensor("float32", {4}, data.data(), sizeof(data));
}

static void expect(const ca::Tensor& value, float x) {
    Vector data{};
    value.copy_to(data.data(), sizeof(data));
    if (value.dtype != "float32" || value.shape != std::vector<std::ptrdiff_t>{4} ||
        data != Vector{x, x, x, x})
        throw std::runtime_error("incorrect native result");
}

int main(int argc, char** argv) try {
    if (argc == 1) {
        auto value = filled(3);
        expect(value, 3);
        try {
            float too_small;
            value.copy_to(&too_small, sizeof(too_small));
            throw std::runtime_error("short destination accepted");
        } catch (const std::invalid_argument&) {}
        try {
            ca::Kernel{}.describe();
            throw std::runtime_error("absent model accepted");
        } catch (const std::invalid_argument&) {}
        std::cout << "Core AI tensor round-trip OK\n";
        return 0;
    }
    if (argc > 3)
        throw std::invalid_argument("usage: standalone [ADD_EXPORT [ACCUMULATOR_EXPORT]]");

    Jit jit(deep_jit::Config(std::filesystem::current_path(), "COREAI"));
    auto model = jit.backend.load_export(argv[1]);
    ca::Tensors inputs{{"x", filled(3)}}, outputs;
    jit.launch(model, {}, inputs, ca::Tensors{}, &outputs);
    model.reset();  // Results own their storage.
    expect(outputs.at("y"), 4);
    auto raw = jit.backend.load_asset(std::filesystem::path(argv[1]) / "model.aimodel");
    jit.launch(raw, {"main"}, inputs, ca::Tensors{}, &outputs);
    expect(outputs.at("y"), 4);

    std::vector<std::future<void>> callers;
    for (int i = 0; i < 8; ++i) {
        callers.emplace_back(std::async(std::launch::async, [&, i] {
            ca::Tensors in{{"x", filled(i)}}, out;
            for (int j = 0; j < 8; ++j) {
                jit.launch(raw, {"main"}, in, ca::Tensors{}, &out);
                expect(out.at("y"), i + 1);
            }
        }));
    }
    for (auto& caller : callers)
        caller.get();

    if (argc == 3) {
        auto accumulator = jit.backend.load_export(argv[2]);
        ca::Tensors a{{"total", filled(0)}}, b{{"total", filled(2)}};
        jit.launch(accumulator, {"add"}, inputs, a, &outputs);
        expect(outputs.at("y"), 6);
        jit.launch(accumulator, {"add"}, inputs, b, &outputs);
        expect(outputs.at("y"), 10);
        jit.launch(accumulator, {"subtract"}, inputs, a, &outputs);
        expect(outputs.at("y"), 0);
        expect(a.at("total"), 0);
        expect(b.at("total"), 5);
    }
    std::cout << "Core AI standalone OK (" << raw->device << ")\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
