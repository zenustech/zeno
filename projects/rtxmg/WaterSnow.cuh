// Included by WaterRain.cu. Bake a shared crystal atlas once, only for snow.
// Keep sixfold symmetry so that a flake can settle in any equivalent orientation.
__device__ float crystalCoverage(float edge) {
    return rain::fade(.5f+edge*(FlakeSize*.35f));
}
// Half thickness in units of crystal radius. The growth steps and the
// dished centre have their own relief, independent of the frost pattern.
struct CrystalLayer {
    float coverage,height,frost,rough;
    __device__ void plate(float edge,float width,float haze) {
        const float rim=__saturatef(1.f-fabsf(edge-.014f)/.014f);
        const float step=__saturatef(1.f-fabsf(edge-1.65f*width)/.010f);
        const float ridge=__saturatef(1.f-edge/(1.32f*width));
        const float band=.5f+.5f*cosf(edge*155.f);
        const float h=__saturatef((edge+.003f)*65.f)*
            (.009f+.007f*ridge+.006f*rim+.003f*step+.0012f*band+.005f*haze);
        coverage=fmaxf(coverage,crystalCoverage(edge));
        if(h>height) {
            height=h;
            frost=.025f+.24f*haze+.24f*rim+.12f*step+.10f*ridge+.035f*band;
            rough=.047f+.10f*haze+.084f*ridge+.04f*step;
        }
    }
};
__device__ float hexEdge(float2 q,float radius) {
    q=make_float2(fabsf(q.x),fabsf(q.y));
    return .8660254f*radius-fmaxf(q.y,.8660254f*q.x+.5f*q.y);
}
__device__ float branch(float2 p,float2 a,float2 b,float width) {
    const auto d=b-a;
    const float t=__saturatef(dot(p-a,d)/dot(d,d));
    return width*(1.f-.5f*t)-length(p-a-d*t);
}
__device__ CrystalLayer crystalLayer(float2 q,unsigned index) {
    const auto family=Crystal(index/FlakesPerFamily);
    const unsigned seed=rain::hash(index);
    const float a=unit(seed+1),b=unit(seed+2),c=unit(seed+3);
    const float stem=.022f+.021f*a;
    // Vary growth across the stem and tips, keeping the six sector boundaries continuous.
    const float g=unit(seed^unsigned(q.x*39.f)^(unsigned(q.y*39.f)<<8));
    q.y*=.989f+.022f*g;
    const float tip=.89f+.06f*b;
    CrystalLayer ice{};
    ice.plate(hexEdge(q,.115f+.14f*c),.019f,.58f);
    float edge=branch(q,{0,0},{tip,0},stem);
    if(family==Crystal::Hexagon) {
        const float facet=hexEdge(q,.79f+.14f*c);
        ice.plate(facet,.024f+.034f*b,.21f+.19f*a);
        ice.plate(facet-.16f-.21f*b,.014f,.31f);
        edge=fminf(edge-.016f,facet);
        const float pit=hexEdge(q-make_float2(.48f+.09f*a,0),.078f+.064f*c);
        ice.plate(pit,.014f,.28f);
    } else if(family==Crystal::Sector || family==Crystal::Stellar) {
        // A sector fills most of the wedge. A stellar plate has long pointed blades.
        const bool sector=family==Crystal::Sector;
        const float slope=sector?.45f+.10f*a:.19f+.18f*a;
        const float end=sector?hexEdge(q,tip):(tip-q.x)*(.67f+.64f*c)-q.y;
        const float ribs=fabsf(remainderf(q.x-.57735f*q.y,.12f+.05f*c));
        const float blade=fminf(end,q.x*slope-q.y-.52f*ribs);
        ice.plate(blade,.019f+.018f*b,.34f+.21f*c);
        for(int j=1;j<=3;++j) {
            const float x=.115f+j*(.14f+.036f*c);
            const float vein=branch(q,{x,0},{x+.22f,.38105f},.014f);
            edge=fmaxf(edge,fminf(blade,vein-.004f));
        }
    } else if(family==Crystal::PlatesOnArms) {
        const float radius=.14f+.15f*b;
        ice.plate(hexEdge(q-make_float2(tip-radius,0),radius),.023f,.49f);
        const float2 collar=make_float2(.26f+.15f*a,0);
        ice.plate(hexEdge(q-collar,.046f+.12f*c),.014f,.60f);
        const float len=.09f+.15f*unit(seed+4);
        edge=fmaxf(edge,branch(q,collar,collar+len*make_float2(.5f,.8660254f),.021f));
    } else {
        const bool fern=family==Crystal::Fern;
        const int count=(fern?7:3)+int(3.f*c);
        const float2 axis=make_float2(.5f,.8660254f);
        for(int j=0;j<count;++j) {
            const float t=(j+.25f+.37f*unit(seed+4+j))/count;
            const float2 root=make_float2(.16f+.68f*t,0);
            const float len=(.15f+.23f*sinf(3.14159f*t))*(.68f+.38f*unit(seed+16+j));
            const float width=fern?.014f+.009f*b:stem*(.67f+.45f*unit(seed+28+j));
            edge=fmaxf(edge,branch(q,root,root+len*axis,width));
            // Stagger the finer growth at the same 60-degree angle as the parent.
            for(int k=0;k<(fern?3:2);++k) {
                const float h=unit(seed+48+4*j+k);
                const auto bud=root+(.19f+.26f*k+.1f*h)*len*axis;
                const float reach=len*(.09f+.31f*h);
                edge=fmaxf(edge,branch(q,bud,bud+make_float2(reach,0),.010f));
            }
            const float cap=.01f+.043f*unit(seed+112+j);
            ice.plate(hexEdge(q-root-len*axis,cap),.009f,.56f);
        }
    }
    // Grain stays in the folded crystal coordinates, independent of frame and camera.
    const float frost=unit(seed^unsigned(q.x*64.f)^(unsigned(q.y*64.f)<<8));
    // A prism rises above the plate along each branch. Shallow grooves
    // on either side of its spine catch light as the crystal turns.
    const float shoulder=__saturatef(1.f-fabsf(edge-.011f)/.010f);
    const float spine=__saturatef(edge*25.f);
    const float h=__saturatef((edge+.003f)*70.f)*(.014f+.026f*spine+.004f*shoulder);
    ice.coverage=fmaxf(ice.coverage,crystalCoverage(edge));
    if(h>ice.height) {
        ice.height=h;
        ice.frost=.22f+.27f*shoulder+.15f*spine;
        ice.rough=.085f+.05f*spine+.06f*shoulder;
    }
    ice.frost*=.78f+.38f*frost+.18f*g;
    ice.rough*=.84f+.32f*g;
    return ice;
}
__global__ void bakeSnow(unsigned char* atlas) {
    const int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y,i=blockIdx.z;
    const float2 p=make_float2(x+.5f,y+.5f)*(2.f/FlakeSize)-make_float2(1.f);
    constexpr float sector=1.04719755f;
    const float a=fabsf(remainderf(atan2f(p.y,p.x),sector));
    const float2 q=length(p)*make_float2(cosf(a),sinf(a));
    const auto layer=crystalLayer(q,i);
    auto* image=atlas+i*FlakeStride;
    const int j=y*FlakeSize+x;
    image[j]=__float2uint_rn(255.f*layer.coverage);
    image[MapSize+j]=__float2uint_rn((255.f/MaxRelief)*layer.height);
    image[2*MapSize+j]=__float2uint_rn(255.f*layer.frost);
    image[3*MapSize+j]=__float2uint_rn(255.f*layer.rough);
    const float opacity=layer.coverage*(.20f+.84f*layer.frost);

    // Also integrate a 8x8 footprint for small crystals. Thin branches would
    // otherwise flicker as they cross a pixel during a fall or melt.
    __shared__ float tile[16][16];
    tile[threadIdx.y][threadIdx.x]=opacity;
    __syncthreads();
    if((x&7) || (y&7))return;
    float sum=0.f;
    for(int j=0;j<8;++j)for(int k=0;k<8;++k)sum+=tile[threadIdx.y+j][threadIdx.x+k];
    image[4*MapSize+y/8*SmallFlake+x/8]=__float2uint_rn((255.f/64.f)*sum);
}
__device__ float alphaSnow(const unsigned char* image,float2 uv,float size) {
    if(size>=112.f)return flakeSample<FlakeSize>(image,uv);
    const float2 q=2.f*uv-make_float2(1.f);
    const float coarse=.67f*rain::fade(1.25f-1.28f*dot(q,q));
    if(size<3.f)return coarse;
    const float small=flakeSample<SmallFlake>(image+4*MapSize,uv);
    if(size<=32.f)return coarse+(small-coarse)*rain::fade((size-3.f)*.10f);
    const float fine=flakeSample<FlakeSize>(image,uv);
    return small+(fine-small)*rain::fade((size-32.f)/80.f);
}
// Integrate the filtered environment once per field. Limit the HDR core
// already represented by the key, retaining the colour of the sky fill.
__global__ void snowFill(float4* map,float limit) {
    float3 sum=make_float3(0.f);
    float weight=0.f;
    for(int i=threadIdx.x;i<LensWidth*LensHeight;i+=32) {
        const float w=sinf((float(i/LensWidth)+.5f)*(3.14159265f/LensHeight));
        sum+=w*clamp(make_float3(map[i]),0.f,limit);
        weight+=w;
    }
    for(int d=16;d;d/=2) {
        sum.x+=__shfl_down_sync(~0u,sum.x,d);
        sum.y+=__shfl_down_sync(~0u,sum.y,d);
        sum.z+=__shfl_down_sync(~0u,sum.z,d);
        weight+=__shfl_down_sync(~0u,weight,d);
    }
    if(!threadIdx.x)map[LensWidth*LensHeight]=make_float4(sum/weight,0.f);
}
struct Snow {
    float size,flutter,time,fall,melt,shutter,clumping;
    float2 drift;
    unsigned seed,shapeCount,clumpMaxSize;
    IceLight lighting;
    const unsigned char* atlas;
};
// Interleave the six crystal families starting at a seed-selected variant.
// Keep any shape already in the selection and redistribute only the others.
__device__ unsigned snowShape(const Snow& snow,unsigned key) {
    const unsigned original=key%Variants;
    if(snow.shapeCount==Variants)return original;
    constexpr unsigned families=unsigned(Crystal::Count);
    const unsigned first=snow.seed%Variants;
    const unsigned offset=(original+Variants-first)%Variants;
    const unsigned rank=(offset%FlakesPerFamily)*families+offset/FlakesPerFamily;
    if(rank<snow.shapeCount)return original;
    const unsigned k=__umulhi(key,snow.shapeCount);
    return (first+(k%families)*FlakesPerFamily+k/families)%Variants;
}
// One companion per arm at most. The parent counts toward the size limit.
__device__ unsigned snowCompanions(const Snow& snow,unsigned seed) {
    if(snow.clumpMaxSize<=1 || unit(seed+11)>=snow.clumping)return 0;
    return 1u+unsigned(unit(seed+12)*(snow.clumpMaxSize-1));
}
// Intersect the exposure interval with one axis of a moving crystal.
__device__ void clipExposure(float uv,float delta,float& begin,float& end) {
    if(fabsf(delta)<1.e-8f) {
        if(uv<0.f || uv>1.f)end=begin;
        return;
    }
    const float a=-uv/delta,b=(1.f-uv)/delta;
    begin=fmaxf(begin,fminf(a,b));
    end=fminf(end,fmaxf(a,b));
}

__device__ float2 snowDrift(float phase,float flutter) {
    return flutter*make_float2(.105f*sinf(phase)+.023f*sinf(2.f*phase),
                               .088f*cosf(phase)+.024f*sinf(3.f*phase));
}

// Reconstruct the landing from the same trajectory as the airborne flake.
// Age is measured against the rest plane so a passing crest cannot restart
// melting. The published displacement moves the contact with the waves.
struct Landing {
    float age;
    float3 normal;
};
__device__ bool settle(const Projection& p,const Receivers& water,const Snow& snow,
                       float speed,float hz,float& phase,float3& center,Landing& landing) {
    const auto& c=p.camera;
    const auto airborne=center+c.eye;
    const Receiver* selected=nullptr;
    float best=-FLT_MAX;
    float2 local{};
    for(unsigned i=0;i<water.count;++i) {
        const auto& r=water[i];
        const auto& s=*r.surface;
        const auto q=restXZ(r,airborne.x,airborne.z);
        float y=s.center[1];
        if(s.ocean.radius>0.f) {
            if(!planetContains(s,q.x,q.y))continue;
            y+=planetRise(s.ocean.radius,planetUpAt(s,q.x,q.y));
        }
        const float level=transformPoint(r.world,{q.x,y,q.y}).y;
        if(level<=best || airborne.y>level+.25f)continue;
        const float age=(level-airborne.y)/speed;
        const float elapsed=fminf(snow.melt,fmaxf(0.f,age));
        const float frozen=phase-6.28318531f*hz*elapsed;
        const auto shift=snowDrift(frozen,snow.flutter)-snowDrift(phase,snow.flutter)-p.wind*elapsed;
        const auto hit=restXZ(r,airborne.x+shift.x,airborne.z+shift.y);
        if(!contains(s,hit))continue;
        best=level;selected=&r;local=hit;
    }
    if(!selected)return false;
    landing.age=(best-airborne.y)/speed;
    if(landing.age>=snow.melt)return true;
    phase-=6.28318531f*hz*fmaxf(landing.age,0.f);

    const auto& r=*selected;
    const auto& s=*r.surface;
    Horizontal h{};
    auto wave=sample(s,local.x,local.y,s.choppiness>0.f?&h:nullptr);
    addInteraction(s,local.x,local.y,wave,&h);
    h.slopes(wave.dx,wave.dz);
    float3 tx{1.f,wave.dx,0.f},tz{0.f,wave.dz,1.f},delta{h.x,wave.height,h.z};
    if(s.ocean.radius>0.f) {
        const auto up=planetUpAt(s,local.x,local.y);
        tx=planetFrame(up,tx);tz=planetFrame(up,tz);delta=planetFrame(up,delta);
        delta.y+=planetRise(s.ocean.radius,up);
    }
    const auto tangentX=transformVector(r.world,tx);
    const auto tangentZ=transformVector(r.world,tz);
    float3 normal=normalize(cross(tangentZ,tangentX));
    if(normal.y<0.f)normal=-normal;
    landing.normal=normal;
    const float3 surface=transformPoint(r.world,{local.x+delta.x,s.center[1]+delta.y,local.y+delta.z});
    const float gap=fmaxf(0.f,airborne.y-best);
    const float attach=rain::fade(1.f-gap*4.f);
    // Lift by roughly one depth quantization step to avoid z-fighting
    // against the tessellated water. Foreground geometry still occludes it.
    const float lift=fmaxf(.0006f,.00085f*dot(surface-c.eye,c.front));
    center=lerp(center,surface-c.eye+make_float3(0.f,gap,0.f)+lift*normal,attach);
    return true;
}

// Rewind along the flake's own path, including wind and flutter. Sampling
// only the current XZ would slide landed crystals across a sloping roof.
__device__ bool settleMesh(const Projection& p,const WeatherMap& map,const Snow& snow,
                           float speed,float hz,float& phase,float3& center,Landing& landing) {
    float level;
    float2 slope;
    if(!weatherSurface(map,center.x,center.z,level,slope))return false;
    const float gap=center.y-level;
    landing.age=-gap/speed;
    if(gap>0.f) {
        landing.normal=normalize(make_float3(-slope.x,1.f,-slope.y));
        return true;
    }
    if(snow.melt==0.f)return true;
    const float omega=6.28318531f*hz;
    const float2 wobble=snowDrift(phase,snow.flutter);
    auto position=[&](float t) {
        const auto shift=snowDrift(phase-omega*t,snow.flutter)-wobble-p.wind*t;
        return make_float3(center.x+shift.x,center.y+speed*t,center.z+shift.y);
    };
    // Bracket contact before refining. A crystal below the receiver for its
    // entire lifetime has already melted, including under an overhang.
    float lo=0.f,hi=snow.melt;
    float low=gap,high=0.f;
    const auto past=position(hi);
    if(!weatherSurface(map,past.x,past.z,level,slope) || (high=past.y-level)<=0.f) {
        landing.age=snow.melt;
        return true;
    }
    float3 at{};
    for(int k=0;k<7;++k) {
        const float t=lo+(hi-lo)*(-low/(high-low));
        at=position(t);
        if(!weatherSurface(map,at.x,at.z,level,slope)) {
            landing.age=snow.melt;
            return true;
        }
        landing.age=t;
        const float delta=at.y-level;
        if(fabsf(delta)<.0001f)break;
        if(delta>0.f){hi=t;high=delta;}
        else {lo=t;low=delta;}
    }
    // Discontinuities are vertical edges, not landing surfaces.
    if(fabsf(at.y-level)>.004f || dot(slope,slope)>2.5f) {
        landing.age=snow.melt;
        return true;
    }
    phase-=omega*landing.age;
    landing.normal=normalize(make_float3(-slope.x,1.f,-slope.y));
    center=make_float3(at.x,level,at.z)+fmaxf(.00065f,.00085f*dot(at,p.camera.front))*landing.normal;
    return true;
}

constexpr float SnowCell=.5f;
constexpr int SnowRadius=36;
__device__ Flake projectFlake(const Projection& p,const Snow& snow,float lanes,const Receivers& water,
                              unsigned& seed,float& airborne,unsigned& companions) {
    const CameraInfo& c=p.camera;
    const int ix=int(blockIdx.x*blockDim.x+threadIdx.x)-SnowRadius+int(floorf((c.eye.x-snow.drift.x)/SnowCell));
    const int iz=int(blockIdx.y*blockDim.y+threadIdx.y)-SnowRadius+int(floorf((c.eye.z-snow.drift.y)/SnowCell));
    const unsigned id=rain::hash(unsigned(ix)*0x27d4eb2du^unsigned(iz)*0x9e3779b9u^
                                 blockIdx.z*0x85ebca6bu^snow.seed);
    seed=id;
    airborne=1.f;
    if(unit(id+1)>=lanes-blockIdx.z)return {};
    const float speed=snow.fall*(.76f+.48f*unit(id+2));
    // Recycle well above and below the camera, with a fade at both ends.
    constexpr float period=16.f;
    const float y=remainderf(period*unit(id+3)-speed*snow.time-c.eye.y,period);
    if(!water.count && !water.mesh.heights && y+c.eye.y<p.ground-.03f)return {};
    constexpr float tau=6.28318531f;
    const float hz=.32f+.57f*unit(id+4);
    float phase=tau*(unit(id+5)+hz*snow.time);
    const float flutter=snow.flutter;
    const float2 wobble=snowDrift(phase,flutter);
    float3 center={(ix+unit(id+6))*SnowCell+snow.drift.x-c.eye.x+wobble.x,y,
                   (iz+unit(id+7))*SnowCell+snow.drift.y-c.eye.z+wobble.y};
    Landing landing{};
    const bool receiver=(water.mesh.heights && settleMesh(p,water.mesh,snow,speed,hz,phase,center,landing)) ||
        (water.count && snow.melt>0.f && settle(p,water,snow,speed,hz,phase,center,landing));
    if(receiver && landing.age>=snow.melt)return {};
    const float melt=receiver && landing.age>0.f?rain::fade(landing.age/snow.melt):0.f;
    const float visibility=receiver?1.f-melt:rain::fade((y+c.eye.y-p.ground)*12.f);
    if(visibility<=0.f)return {};
    const float z=dot(c.front,center);
    const float dist2=dot(center,center);
    if(z<=.12f || dist2>256.f)return {};
    const float diameter=snow.size*(.56f+.88f*unit(id+8))*(1.f-.48f*melt);
    const float pixel=z*c.height/(p.height*c.focal_length);
    const float size=diameter/pixel;
    const float radius=.5f*sqrtf(diameter*diameter+2.56f*pixel*pixel);
    const auto point=dlssProject(c,center,p.width,p.height);
    // Differentiate snowDrift at mid-exposure. Stop on contact, before
    // moving the landed crystal along with its receiving surface.
    const auto velocity=p.wind+(tau*hz*flutter)*make_float2(
        .105f*cosf(phase)+.046f*cosf(2.f*phase),-.088f*sinf(phase)+.072f*cosf(3.f*phase));
    const float exposure=receiver?fminf(snow.shutter,fmaxf(0.f,-2.f*landing.age)):snow.shutter;
    float3 travel=make_float3(velocity.x,-speed,velocity.y)*exposure;
    // Keep both endpoints in front of the projection plane at extreme winds.
    const float dz=fabsf(dot(c.front,travel));
    if(dz>.8f*z)travel*=.8f*z/dz;
    companions=snowCompanions(snow,id);
    const float pad=((companions?3.f:2.f)*radius+length(travel))/pixel;
    if(point.x < -pad || point.x>p.width+pad || point.y < -pad || point.y>p.height+pad)return {};
    float spin=tau*unit(id+9)+flutter*(.68f*sinf(phase)+.22f*cosf(2.f*phase));
    // A falling plate tumbles about an axis in the horizontal plane.
    // Keep its orientation independent of the viewer, including on landing.
    float tilt=1.44f*sinf(phase+tau*unit(id+10))*fminf(1.f,flutter);
    float3 right={1,0,0},up={0,0,-1},front={0,1,0};
    if(receiver && landing.age>-.10f) {
        const float flat=rain::fade(1.f+10.f*landing.age);
        front=normalize(lerp(front,landing.normal,flat));
        const auto bend=(make_float3(0,1,0)+front)/(1.f+front.y);
        right-=bend*front.x;
        up+=bend*front.z;
        airborne=1.f-flat;
        tilt*=airborne;
    }
    const float3 axis=right*cosf(spin)+up*sinf(spin);
    const float3 other=up*cosf(spin)-right*sinf(spin);
    float3 u=radius*axis,v=radius*(other*cosf(tilt)+front*sinf(tilt));
    // Unresolved flakes use a round, filtered footprint. Turn the plane
    // towards the viewer without changing the resolved frame.
    const float facingSize=companions?6.f+12.f*airborne:6.f;
    if(size<facingSize) {
        const float3 sight=normalize(-center);
        const float3 n=normalize(cross(u,v));
        const float3 target=dot(n,sight)<0.f?-sight:sight;
        const float3 face=normalize(lerp(n,target,rain::fade((facingSize-size)/(facingSize-2.f))));
        const float3 bend=(n+face)/(1.f+dot(n,face));
        u-=bend*dot(u,face);
        v-=bend*dot(v,face);
    }
    const float weight=p.strength*rain::fade((z-.12f)*5.f)*rain::fade((256.f-dist2)/125.f)*
        rain::fade((.5f-fabsf(y)/period)*8.f)*visibility*
        (size*size/(size*size+2.56f));
    if(weight<.002f)return {};
    return {center,u,v,travel,size,weight,snowShape(snow,id),unsigned(185.f+67.f*cosf(tilt))};
}

// Grow a stable aggregate in the primary crystal's local frame. Attach
// smaller crystals to separate arms, with different habits and inclinations.
// The contact point on each arm survives tumbling and flattening on water.
__device__ Flake attachedCrystal(const Snow& snow,const Flake& f,unsigned seed,unsigned index,float airborne) {
    const unsigned id=seed+16+index*6;
    const float scale=.53f+.46f*unit(id);
    const float size=scale*f.size;
    const float filter=rsqrtf(f.size*f.size+2.56f);
    const float radius=sqrtf(size*size+2.56f)*filter;
    const float angle=1.04719755f*float((seed%6u+5u*index)%6u);
    const float3 arm=cosf(angle)*f.u+sinf(angle)*f.v;
    const float3 side=cosf(angle)*f.v-sinf(angle)*f.u;
    const float3 normal=cross(f.u,f.v)*rsqrtf(dot(f.u,f.u));
    const float tilt=(unit(id+2)-.5f)*2.28f*airborne;
    const float3 tangent=cosf(tilt)*side+sinf(tilt)*normal;
    const float spin=unit(id+3)*1.04719755f;
    const float3 u=radius*(cosf(spin)*arm+sinf(spin)*tangent);
    const float3 v=radius*(cosf(spin)*tangent-sinf(spin)*arm);
    const float3 center=f.center+arm*((.58f+.28f*unit(id+4))*f.size*filter);
    const float weight=f.weight*(scale*scale)/(radius*radius);
    return {center,u,v,f.travel,size,weight,snowShape(snow,rain::hash(id+5)),f.light};
}

__device__ void rasterFlake(const Projection& p,const Snow& snow,const Flake& f,int lane,int step,int row=0,int rows=1) {
    const auto* image=snow.atlas+f.texture*FlakeStride;
    const auto& c=p.camera;
    // The projection of a translated plate lies within the convex hull
    // of its endpoint bounds. Restrict diagonal streaks to a strip per row.
    const auto open=dlssProject(c,f.center-.5f*f.travel,p.width,p.height);
    const auto shut=dlssProject(c,f.center+.5f*f.travel,p.width,p.height);
    float2 extent=make_float2(0.f);
    for(int k=0;k<8;++k) {
        const auto pt=f.center+((k&1)?f.u:-f.u)+((k&2)?f.v:-f.v)+((k&4)?.5f:-.5f)*f.travel;
        const auto d=dlssProject(c,pt,p.width,p.height)-((k&4)?shut:open);
        extent=fmaxf(extent,make_float2(fabsf(d.x),fabsf(d.y)));
    }
    const auto lo=fminf(open,shut)-extent,hi=fmaxf(open,shut)+extent;
    const bool diagonal=fabsf(shut.y-open.y)>2.f*extent.y && fabsf(shut.x-open.x)>2.f*extent.x;
    const float slope=diagonal?(shut.x-open.x)/(shut.y-open.y):0.f;
    const float margin=extent.x+fabsf(slope)*extent.y;
    const int i0=max(0,int(lo.x)),i1=min(int(p.width)-1,int(hi.x));
    const int j0=max(0,int(lo.y)),j1=min(int(p.height)-1,int(hi.y));
    const float inv=rsqrtf(dot(f.u,f.u));
    IceFrame frame{f.u*inv,f.v*inv,{},normalize(-f.center)};
    frame.n=cross(frame.u,frame.v);
    if(dot(frame.eye,frame.n)<0.f)frame.n=-frame.n;
    unsigned light=f.light;
    if(f.size<8.f && snow.lighting.active()) {
        float alpha=1.f;
        light=shadeIce(snow.lighting,frame,{},0.f,alpha,f.light);
    }
    // The two original triangles share a plane. For a fixed pixel, both
    // depth and UV on that plane are affine in shutter time. Integrate the
    // entire footprint once so the diagonal cannot bisect a moving streak.
    const auto dx=c.right*(c.width/(p.width*c.focal_length));
    const auto dy=c.up*(c.height/(p.height*c.focal_length));
    const auto origin=c.front+dx*(.5f+p.width*(c.horizontal_shift-.5f))+
                              dy*(.5f+p.height*(c.vertical_shift-.5f));
    const float plane=dot(frame.n,f.center),motion=dot(frame.n,f.travel);
    for(int j=j0+row;j<=j1;j+=rows) {
        const float x=open.x+(j+.5f-open.y)*slope;
        const int left=diagonal?max(i0,int(floorf(x-margin))):i0;
        const int right=diagonal?min(i1,int(floorf(x+margin))):i1;
        for(int i=left+lane;i<=right;i+=step) {
            const auto ray=origin+i*dx+j*dy;
            const float denom=dot(frame.n,ray);
            if(fabsf(denom)<1.e-7f)continue;
            const float depth=plane/denom,dz=motion/denom;
            const auto hit=ray*depth-f.center,velocity=ray*dz-f.travel;
            const auto uv=make_float2(.5f)+(.5f*inv)*make_float2(dot(hit,frame.u),dot(hit,frame.v));
            const auto duv=(.5f*inv)*make_float2(dot(velocity,frame.u),dot(velocity,frame.v));
            float begin=-.5f,end=.5f;
            clipExposure(uv.x,duv.x,begin,end);
            clipExposure(uv.y,duv.y,begin,end);
            if(begin>=end)continue;
            const float mid=(begin+end)*.5f;
            const float z=depth+dz*mid;
            if(!(z>0.f))continue;
            const int taps=min(16,1+int((end-begin)*length(duv)*fmaxf(4.f,f.size)));
            const float dt=(end-begin)/taps;
            float alpha=0.f;
            for(int k=0;k<taps;++k)
                alpha+=alphaSnow(image,uv+duv*(begin+(k+.5f)*dt),f.size);
            alpha*=dt;
            if(alpha<=0.f)continue;
            unsigned rgb=light;
            if(snow.lighting.active() && f.size>=8.f) {
                const auto q=uv+mid*duv;
                const auto ice=crystalDetail(image,q,f.size);
                IceExit exit{};
                if(f.size>65.f)exit=sheetExit(frame,ice,image,q,f.size,snow.lighting.source.key);
                rgb=shadeIce(snow.lighting,frame,ice,f.size,alpha,f.light,exit);
            }
            publishSnow(p,i,j,z,snow.lighting.active()?LitDrop:Snowflake,rgb,f.weight*alpha);
        }
    }
}
// A single nearby crystal can occupy most of the viewport. Distribute its
// scanlines across warps. Overflow uses the ordinary path without dropping flakes.
__global__ void shadeCloseSnow(Projection p,Snow snow,const CloseSnow* close,bool solid=false) {
    const unsigned count=min(close->count,CloseSnow::Capacity);
    if(!count)return;
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const unsigned warps=gridDim.x*blockDim.x/32;
    const unsigned i=warp%count;
    if(solid && solidSize(close->flakes[i],p)>=SolidPixels)return;
    rasterFlake(p,snow,close->flakes[i],threadIdx.x&31,32,warp/count,1+(warps-1-i)/count);
}
__device__ void submitFlake(const Projection& p,const Snow& snow,const Flake& f,CloseSnow* close) {
    if(f.size>=32.f) {
        const unsigned slot=atomicAdd(&close->count,1u);
        if(slot<CloseSnow::Capacity) {
            close->flakes[slot]=f;
            return;
        }
    }
    // Decouple sparse field generation from shading. When both queues fill,
    // immediately shade the overflow so no crystal is lost.
    const unsigned slot=atomicAdd(&close->smallCount,1u);
    if(slot<CloseSnow::SmallCapacity)close->smallFlakes[slot]=f;
    else rasterFlake(p,snow,f,0,1);
}
__global__ void shadeSmallSnow(Projection p,Snow snow,const CloseSnow* close) {
    // Distribute scanlines across all available warps. A few long streaks
    // must not serialize the tail of a sparse field on a single warp.
    const unsigned count=min(close->smallCount,CloseSnow::SmallCapacity);
    if(!count)return;
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const unsigned warps=gridDim.x*blockDim.x/32;
    const unsigned i=warp%count;
    const unsigned n=1+(warps-1-i)/count;
    const unsigned lane=threadIdx.x&31;
    const unsigned k=warp/count;
    rasterFlake(p,snow,close->smallFlakes[i],lane&15,16,2*k+(lane>>4),2*n);
}
__global__ void snowfall(Projection p,Snow snow,float lanes,Receivers water,CloseSnow* close) {
    if(!(blockIdx.x|blockIdx.y|blockIdx.z|threadIdx.x|threadIdx.y))close->key=snow.lighting.source.key;
    unsigned seed,count;
    float airborne;
    const auto f=projectFlake(p,snow,lanes,water,seed,airborne,count);
    if(f.weight<=0.f)return;
    if(!count) {
        submitFlake(p,snow,f,close);
        return;
    }
    const float detail=rain::fade((f.size-6.f)/12.f);
    // For small clusters only their combined silhouette is visible.
    // Grow it by the occupied fraction of the arms, gradually resolving
    // individual branches and tips as the cluster approaches the camera.
    auto core=f;
    const float scale=1.f+(1.f-detail)*(.19f+.078f*count+.18f*unit(seed+13));
    core.u*=scale;core.v*=scale;
    core.weight*=1.f+.32f*(1.f-detail);
    // Match the aggregate shading to its unresolved subcrystals. The
    // width above controls coverage, size here controls optical detail.
    core.size*=.44f+.56f*detail;
    submitFlake(p,snow,core,close);
    if(detail==0.f)return;
    for(unsigned i=0;i<count;++i) {
        auto member=attachedCrystal(snow,f,seed,i,airborne);
        member.weight*=detail;
        submitFlake(p,snow,member,close);
    }
}
void projectSnow(Projection p,const Precipitation& f,const unsigned char* atlas,const Receivers& water,
                 const IceLight& lighting,CloseSnow* close,bool solid,const TraceSnowShadows& traceSnow) {
    Snow s{};
    s.lighting=lighting;
    s.shutter=f.shutter;s.clumping=f.clumping;
    s.shapeCount=std::max(1u,unsigned(f.flakeDiversity*Variants+.5f));
    s.clumpMaxSize=unsigned(f.clumpMaxSize);
    s.atlas=atlas;s.seed=f.seed;s.fall=f.speed;s.size=.001f*f.diameter;s.flutter=f.flutter;s.melt=f.meltTime;
    const float lanes=f.rate*.25f;
    auto launch=[&](double time,float mix) {
        if(mix<=0.f)return;
        s.time=float(time);
        s.drift=p.wind*s.time;
        auto view=p;
        view.strength*=mix;
        snowfall<<<dim3(2*SnowRadius/8,2*SnowRadius/8,unsigned(std::ceil(lanes))),dim3(8,8)>>>(view,s,lanes,water,close);
    };
    // Blend across a short seam instead of quantizing the wind or forcing
    // flakes through the whole 16 m volume within a short animation loop.
    double t=f.time;
    float blend=0.f;
    if(f.loopDuration>0.f) {
        t=std::fmod(t,f.loopDuration);
        if(t<0.)t+=f.loopDuration;
        const float seam=std::min(1.f,.25f*f.loopDuration);
        blend=std::max(0.f,1.f-float(f.loopDuration-t)/seam);
        blend=blend*blend*(3.f-2.f*blend);
    }
    launch(t,1.f-blend);
    launch(t-f.loopDuration,blend);
    if(water.mesh.heights && lighting.active() && traceSnow)traceSnow(close);
    // At least one warp for each possible entry, even with a full queue.
    constexpr unsigned warpsPerBlock=4;
    constexpr unsigned blocks=(CloseSnow::SmallCapacity+warpsPerBlock-1)/warpsPerBlock;
    shadeSmallSnow<<<blocks,32*warpsPerBlock>>>(p,s,close);
    shadeCloseSnow<<<128,256>>>(p,s,close,solid);
}
