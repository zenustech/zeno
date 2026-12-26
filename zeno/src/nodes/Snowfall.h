#pragma once

#include <algorithm>
#include <vector>

namespace zeno::snow {
// Graph time, independent of the renderer, particle loop and shutter. A sample
// controls the interval starting at its frame. Hold the first sample back to
// frame zero so a constant storm also works when evaluated directly at frame N.
class Snowfall {
    struct Change {
        int frame;
        double mm,mmPerFrame;
    };
    std::vector<Change> changes;

public:
    void clear() { changes.clear(); }

    double at(int frame) const {
        if(frame<=0 || changes.empty())return 0.;
        const auto end=std::upper_bound(changes.begin(),changes.end(),frame,
            [](int f,const Change& c){return f<c.frame;});
        const auto& c=*(end-1);
        return c.mm+(frame-c.frame)*c.mmPerFrame;
    }

    double update(int frame,double mmPerFrame) {
        // Replace a re-evaluated sample. Keep the unrounded prefix even when
        // cover saturates, since fresh snowfall still fills new tracks.
        while(!changes.empty() && changes.back().frame>=frame)changes.pop_back();
        if(changes.empty())changes.push_back({0,0.,mmPerFrame});
        const double mm=at(frame);
        if(changes.back().mmPerFrame!=mmPerFrame)
            changes.push_back({frame,mm,mmPerFrame});
        return mm;
    }
};
} // namespace zeno::snow
