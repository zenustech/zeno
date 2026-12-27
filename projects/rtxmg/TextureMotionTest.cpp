#include "TextureMotion.h"
#include <cassert>
#include <iostream>
#include <limits>
int main() {
    using namespace zeno::cluster;
    TextureMotion m;TextureView v;
    assert(!m.update(v,2).active);
    assert(!m.update(v,2).active);
    v.eye={1000,0,0};auto p=m.update(v,2);assert(p.active&&p.eye[0]==2000); // No scene-scale heuristic.
    assert(!m.update(v,2).active); // Stop predicting immediately when movement stops.
    v.eye[0]-=1;p=m.update(v,2);assert(p.active&&p.eye[0]==-2);
    v.eye[0]+=1;p=m.update(v,20);assert(p.eye[0]==4); // Bounded horizon.
    v.horizontal=.95f;v.vertical=.95f;p=m.update(v,2);assert(p.active&&p.right[0]<0&&p.up[1]<0&&p.spread<1);
    v.front={1,0,0};v.right={0,0,-1};p=m.update(v,2);assert(p.reset&&!p.active);
    assert(!m.update(v,2).active);
    v.horizontal*=2;p=m.update(v,2);assert(p.reset&&!p.active);
    v.eye[0]=std::numeric_limits<float>::infinity();p=m.update(v,2);assert(p.reset&&!p.active);
    v.eye[0]=0;assert(!m.update(v,2).active);
    m.reset();v.eye[0]=100;assert(!m.update(v,2).active);
    std::cout<<"13 texture motion checks passed\n";
}
