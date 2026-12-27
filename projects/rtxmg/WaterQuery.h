#pragma once
#include "WaterSettings.h"
#include <memory>

namespace zeno::water {
struct Probe { float x,z; };
struct Contact {
    float x,y,z;          // Displaced position, including sea level
    float nx,ny,nz;
    float vx,vy,vz;       // Velocity of this material point, metres/second
    float restX,restZ,residual;
    int valid;
    float restY;          // Undisturbed local water elevation, including the river grade
    float iceThickness;   // Load-bearing thickness at the probe, in metres
};

// Batched graph-runner interface. Only probe inputs and results cross the
// PCIe bus per frame. Surface-local units are those of MakeWaterSurface.
class QueryField {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    QueryField();
    ~QueryField();
    std::vector<Contact> evaluate(Settings settings,const std::vector<Probe>& probes,bool restSpace=false);
};
}
