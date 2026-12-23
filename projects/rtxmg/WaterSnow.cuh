// Included by WaterRain.cu. Bake four six-fold opacity textures just once.
// At subpixel sizes integrate the silhouette instead of point sampling it.
constexpr int FlakeSize=128,Variants=4;
__device__ float branch(float2 p,float2 a,float2 b,float width) {
    const auto d=b-a;
    return width-length(p-a-d*__saturatef(dot(p-a,d)/dot(d,d)));
}
__global__ void bakeSnow(unsigned char* atlas) {
    const int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y,i=blockIdx.z;
    const float2 p=make_float2(x+.5f,y+.5f)*(2.f/FlakeSize)-make_float2(1.f);
    const float r=length(p);
    constexpr float sector=1.04719755f;
    const float a=fabsf(remainderf(atan2f(p.y,p.x),sector));
    const float2 q=r*make_float2(cosf(a),sinf(a));
    const float w=.026f+.006f*i;
    float edge=fmaxf(.15f+.023f*i-q.x,branch(q,{0,0},{.93f,0},w));
    for(int j=0;j<3+i;++j) {
        const float f=(j+.3f)/(3+i);
        const float s=.19f+.64f*f,len=.12f+.17f*sinf(f*3.14159265f);
        edge=fmaxf(edge,branch(q,{s,0},{s+.50f*len,.866f*len},w*(1.f-.4f*f)));
    }
    atlas[(i*FlakeSize+y)*FlakeSize+x]=(unsigned char)(255.f*rain::fade(.5f+edge*(FlakeSize*.35f)));
}
__device__ float alphaSnow(const unsigned char* image,float2 uv,float size) {
    const float2 q=2.f*uv-make_float2(1.f);
    const float coarse=.67f*rain::fade(1.25f-1.28f*dot(q,q));
    if(size<3.f)return coarse;
    const float2 p=uv*float(FlakeSize-1);
    const int x=min(FlakeSize-2,max(0,int(p.x))),y=min(FlakeSize-2,max(0,int(p.y)));
    const unsigned char* b=image+y*FlakeSize+x;
    const float a=(1.f-p.x+x)*b[0]+(p.x-x)*b[1];
    const float c=(1.f-p.x+x)*b[FlakeSize]+(p.x-x)*b[FlakeSize+1];
    const float tex=(a+(c-a)*(p.y-y))*(1.f/255.f);
    return coarse+(tex-coarse)*rain::fade((size-3.f)*.10f);
}
struct Snow {
    float size,flutter,time,fall;
    float2 drift;
    unsigned seed;
    const unsigned char* atlas;
};
__device__ float cross2(float2 a,float2 b) {return a.x*b.y-a.y*b.x;}
__device__ void flakeTriangle(const Projection& p,const unsigned char* image,float size,
                              float3 a,float3 b,float3 c,bool upper,unsigned light,float weight) {
    const auto x=dlssProject(p.camera,a,p.width,p.height);
    const auto y=dlssProject(p.camera,b,p.width,p.height);
    const auto z=dlssProject(p.camera,c,p.width,p.height);
    const auto e=y-x,f=z-x;
    const float det=cross2(e,f);
    if(fabsf(det)<.0001f)return;
    const int i0=max(0,int(floorf(fminf(x.x,fminf(y.x,z.x)))));
    const int i1=min(int(p.width)-1,int(floorf(fmaxf(x.x,fmaxf(y.x,z.x)))));
    const int j0=max(0,int(floorf(fminf(x.y,fminf(y.y,z.y)))));
    const int j1=min(int(p.height)-1,int(floorf(fmaxf(x.y,fmaxf(y.y,z.y)))));
    const float za=1.f/dot(a,p.camera.front),zb=1.f/dot(b,p.camera.front),zc=1.f/dot(c,p.camera.front);
    for(int j=j0;j<=j1;++j)for(int i=i0;i<=i1;++i) {
        const float2 delta=make_float2(i+.5f,j+.5f)-x;
        const float v=cross2(delta,f)/det,w=cross2(e,delta)/det,u=1.f-v-w;
        if(fminf(u,fminf(v,w))<0.f)continue;
        const float depth=1.f/(u*za+v*zb+w*zc);
        float2 uv=make_float2(v*zb,w*zc)*depth;
        if(upper)uv=make_float2(1.f)-uv;
        publish(p,i,j,depth,Snowflake,light,weight*alphaSnow(image,uv,size));
    }
}
constexpr float SnowCell=.5f;
constexpr int SnowRadius=36;
__global__ void snowfall(Projection p,Snow snow,float lanes) {
    const CameraInfo& c=p.camera;
    const int ix=int(blockIdx.x*blockDim.x+threadIdx.x)-SnowRadius+int(floorf((c.eye.x-snow.drift.x)/SnowCell));
    const int iz=int(blockIdx.y*blockDim.y+threadIdx.y)-SnowRadius+int(floorf((c.eye.z-snow.drift.y)/SnowCell));
    const unsigned id=rain::hash(unsigned(ix)*0x27d4eb2du^unsigned(iz)*0x9e3779b9u^
                                 blockIdx.z*0x85ebca6bu^snow.seed);
    if(unit(id+1)>=lanes-blockIdx.z)return;
    const float speed=snow.fall*(.76f+.48f*unit(id+2));
    // Recycle well above and below the camera, with a fade at both ends.
    constexpr float period=16.f;
    const float y=remainderf(period*unit(id+3)-speed*snow.time-c.eye.y,period);
    if(y+c.eye.y<p.ground-.03f)return;
    constexpr float tau=6.28318531f;
    const float hz=.32f+.57f*unit(id+4);
    const float phase=tau*(unit(id+5)+hz*snow.time);
    const float flutter=snow.flutter;
    const float2 wobble=flutter*make_float2(.105f*sinf(phase)+.023f*sinf(2.f*phase),
                                           .088f*cosf(phase)+.024f*sinf(3.f*phase));
    const float3 center={(ix+unit(id+6))*SnowCell+snow.drift.x-c.eye.x+wobble.x,y,
                         (iz+unit(id+7))*SnowCell+snow.drift.y-c.eye.z+wobble.y};
    const float z=dot(c.front,center);
    const float dist2=dot(center,center);
    if(z<=.12f || dist2>256.f)return;
    const float diameter=snow.size*(.56f+.88f*unit(id+8));
    const float pixel=z*c.height/(p.height*c.focal_length);
    const float size=diameter/pixel;
    const float radius=.5f*sqrtf(diameter*diameter+2.56f*pixel*pixel);
    const auto point=dlssProject(c,center,p.width,p.height);
    const float pad=2.f*radius/pixel;
    if(point.x < -pad || point.x>p.width+pad || point.y < -pad || point.y>p.height+pad)return;
    const float spin=tau*unit(id+9)+flutter*(.68f*sinf(phase)+.22f*cosf(2.f*phase));
    const float tilt=1.16f*sinf(phase+tau*unit(id+10))*fminf(1.f,flutter)*rain::fade(size*.25f);
    const float3 axis=c.right*cosf(spin)+c.up*sinf(spin);
    const float3 other=c.up*cosf(spin)-c.right*sinf(spin);
    const float3 u=radius*axis,v=radius*(other*cosf(tilt)+c.front*sinf(tilt));
    const float weight=p.strength*rain::fade((z-.12f)*5.f)*rain::fade((256.f-dist2)/125.f)*
        rain::fade((.5f-fabsf(y)/period)*8.f)*rain::fade((y+c.eye.y-p.ground)*12.f)*
        (size*size/(size*size+2.56f));
    if(weight<.002f)return;
    const auto* image=snow.atlas+(id%Variants)*FlakeSize*FlakeSize;
    const unsigned light=unsigned(185.f+67.f*cosf(tilt));
    flakeTriangle(p,image,size,center-u-v,center+u-v,center-u+v,false,light,weight);
    flakeTriangle(p,image,size,center+u+v,center-u+v,center+u-v,true,light,weight);
}
void projectSnow(Projection p,const Precipitation& f,const unsigned char* atlas) {
    Snow s{};
    s.atlas=atlas;s.seed=f.seed;s.fall=f.speed;s.size=.001f*f.diameter;s.flutter=f.flutter;
    const float lanes=f.rate*.25f;
    auto launch=[&](double time,float mix) {
        if(mix<=0.f)return;
        s.time=float(time);
        s.drift=p.wind*s.time;
        auto view=p;
        view.strength*=mix;
        snowfall<<<dim3(2*SnowRadius/8,2*SnowRadius/8,unsigned(std::ceil(lanes))),dim3(8,8)>>>(view,s,lanes);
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
}
