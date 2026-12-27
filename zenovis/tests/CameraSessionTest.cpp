#include <zenovis/CameraSession.h>
#include <zeno/utils/FrameCapture.h>
#include <tinygltf/json.hpp>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace cr = zenovis::camera_session;
static unsigned checks = 0;
static void check(bool ok) {
    ++checks;
    if (!ok)
        throw std::runtime_error("Camera session check failed");
}
static cr::Frame frame() {
    cr::Frame f;
    f[cr::width] = 1920;
    f[cr::height] = 1080;
    f[cr::window_width] = 1920;
    f[cr::window_height] = 1080;
    f[cr::render_ratio] = 1;
    f[cr::right_x] = f[cr::up_y] = 1;
    f[cr::front_z] = -1;
    f[cr::focal_length] = .03;
    f[cr::focal_distance] = 2;
    f[cr::sensor_width] = .036;
    f[cr::sensor_height] = .024;
    f[cr::samples] = 1;
    f[cr::max_bounce] = 4;
    f[cr::history_limit] = 16;
    f[cr::seed] = 4294967295.;
    return f;
}
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Pass an output directory");
        const auto root = std::filesystem::absolute(argv[1]) /
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto a = root / "first", b = root / "second";
        auto f = frame();
        cr::validate(f);
        check(!cr::active());
        check(cr::fields().size() == cr::Count);
        check(cr::Count <= 96);
        check(cr::start(a.u8string()));
        check(cr::scene("{\"manifest\":\"fixture\"}") == 1);
        const auto begin = zeno::framecapture::nowMs();
        for (unsigned i = 0; i < 300; ++i) {
            f[cr::eye_x] = float(i) * .125f;
            f[cr::eye_y] = -float(i);
            if (i == 150)
                cr::mark();
            cr::publishRender(f);
            cr::finishViewport(1000 + i * 33., 32., 1920, 1080, 1);
        }
        const auto producerMs = zeno::framecapture::nowMs() - begin;
        const auto stopped = cr::stop();
        check(stopped.frames == 300 && stopped.droppedBatches == 0 && stopped.error.empty());
        check(!cr::active());
        check(stopped.markers == 1 && cr::status().markers == 1);
        cr::mark();
        check(cr::status().markers == 1);
        std::filesystem::path csv;
        for (const auto &p : std::filesystem::directory_iterator(a))
            if (p.path().extension() == ".csv")
                csv = p.path();
        check(!csv.empty());
        std::ifstream input(csv);
        std::string line;
        std::getline(input, line);
        check(line.find("eye_x") != std::string::npos);
        unsigned rows = 0;
        bool footer = false;
        while (std::getline(input, line)) {
            if (line.rfind("# dropped_batches=0", 0) == 0) {
                footer = true;
                continue;
            }
            std::vector<double> values;
            std::istringstream row(line);
            std::string cell;
            while (std::getline(row, cell, ','))
                values.push_back(std::stod(cell));
            check(values.size() == cr::Count + 3);
            check(values[0] == rows + 1);
            check(values[3 + cr::seed] == 4294967295.);
            check(values[3 + cr::eye_y] == -double(rows));
            check(values[3 + cr::marker] == (rows >= 150));
            ++rows;
        }
        check(rows == 300 && footer);
        check(!zeno::framecapture::enabled());
        cr::setReplay(f);
        cr::Frame restored;
        check(cr::replay(restored) && restored.values == f.values);
        cr::clearReplay();
        check(!cr::replay(restored));
        auto invalid = f;
        invalid[cr::eye_z] = std::numeric_limits<double>::quiet_NaN();
        bool rejected = false;
        try {
            cr::setReplay(invalid);
        } catch (...) {
            rejected = true;
        }
        check(rejected);
        invalid = f;
        invalid[cr::width] = 0;
        rejected = false;
        try {
            cr::setReplay(invalid);
        } catch (...) {
            rejected = true;
        }
        check(rejected);
        check(cr::start(b.u8string()));
        cr::publishRender(f);
        cr::stop();
        check(cr::start((root / "third").u8string()));
        cr::finishViewport(0, 1, 1920, 1080, 1);
        check(cr::status().frames == 0);
        cr::stop();
        const auto file = root / "not-a-directory";
        {
            std::ofstream out(file);
            out << "x";
        }
        check(!cr::start(file.u8string()));
        check(!cr::status().error.empty());
        std::printf("%u camera session checks passed; producer %.3f us/frame; no extra GPU diagnostics enabled\n",
                    checks, producerMs * 1000 / 300);
        std::fflush(stdout);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        cr::stop();
        return 1;
    }
}
