#include "RenderCamera.h"
#include "DlssCameraMatrices.h"
#include "DlssReflectance.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
int checks = 0;
void expect(float2 actual, float x, float y)
{
    if (!std::isfinite(actual.x) || !std::isfinite(actual.y) ||
        std::fabs(actual.x - x) > .001f || std::fabs(actual.y - y) > .001f)
        throw std::runtime_error("DLSS motion convention mismatch");
    ++checks;
}
void expectReflectance(float3 actual, float3 expected, float tolerance)
{
    if (!std::isfinite(actual.x) || !std::isfinite(actual.y) || !std::isfinite(actual.z) ||
        std::fabs(actual.x-expected.x)>tolerance || std::fabs(actual.y-expected.y)>tolerance ||
        std::fabs(actual.z-expected.z)>tolerance)
        throw std::runtime_error("DLSS reflectance guide mismatch");
    ++checks;
}
// Independent hemisphere integral: GGX half-vector importance sampling,
// separable Smith masking and Schlick Fresnel. No rational-fit coefficients.
double integrateSpecular(double roughness, double noV, double f0)
{
    constexpr unsigned count=65536;
    constexpr double pi=3.14159265358979323846;
    const double alpha=roughness*roughness, alpha2=alpha*alpha;
    const auto smith=[alpha2](double z){return 2.0/(1.0+std::sqrt(1.0+alpha2*(1.0-z*z)/(z*z)));};
    double sum=0;
    for(unsigned i=0;i<count;++i){
        unsigned bits=i,reversed=0;
        for(unsigned k=0;k<16;++k){reversed=(reversed<<1)|(bits&1);bits>>=1;}
        const double u=(i+.5)/count,phi=2*pi*reversed/count;
        const double hz=std::sqrt((1-u)/(1+(alpha2-1)*u));
        const double hx=std::sqrt(1-hz*hz)*std::cos(phi);
        const double voH=std::sqrt(1-noV*noV)*hx+noV*hz;
        const double noL=2*voH*hz-noV;
        if(noL<=0||voH<=0)continue;
        const double fresnel=f0+(1-f0)*std::pow(1-voH,5);
        sum+=fresnel*smith(noV)*smith(noL)*voH/(hz*noV);
    }
    return sum/count;
}
}
int main()
{
    try {
        CameraInfo camera{};
        camera.right = {1,0,0}; camera.up = {0,1,0}; camera.front = {0,0,-1};
        camera.width = .032f; camera.height = .018f; camera.focal_length = .02f;
        constexpr unsigned w = 640, h = 360;
        const float3 point = {0,0,-5};
        expect(dlssReproject(camera,camera,point,point,w,h),0,0);
        {
            auto checkCut = [&](CameraInfo changed, bool cut) {
                if (xinxinoptix::dlssProjectionCut(changed, camera) != cut ||
                    xinxinoptix::dlssProjectionCut(camera, changed) != cut)
                    throw std::runtime_error("DLSS projection history mismatch");
                ++checks;
            };
            checkCut(camera, false);
            auto zoom = camera;
            zoom.focal_length *= 1.01f;
            checkCut(zoom, false);
            const float3 offAxis{1.f, .5f, -5.f};
            expect(dlssReproject(zoom,camera,offAxis,offAxis,w,h),-.8f,.4f);
            expect(dlssReproject(camera,zoom,offAxis,offAxis,w,h),.8f,-.4f);
            zoom.focal_length = camera.focal_length * 1.019f;
            checkCut(zoom, false);
            zoom.focal_length = camera.focal_length * 1.021f;
            checkCut(zoom, true);
            zoom.focal_length = 0.f;
            checkCut(zoom, true);
            zoom.focal_length = std::numeric_limits<float>::quiet_NaN();
            checkCut(zoom, true);
            auto shifted = camera;
            shifted.horizontal_shift = .1f;
            checkCut(shifted, true);
            auto shiftedZoom = shifted;
            shiftedZoom.focal_length *= 1.019f;
            if (!xinxinoptix::dlssProjectionCut(shiftedZoom, shifted))
                throw std::runtime_error("DLSS off-center zoom exceeds edge budget");
            ++checks;
            auto resized = camera;
            resized.height *= 2.f;
            checkCut(resized, true);
        }
        // A surface moving right/up maps back left/down in top-left pixels.
        expect(dlssReproject(camera,camera,{.1f,0,-5},point,w,h),-8,0);
        expect(dlssReproject(camera,camera,{0,.1f,-5},point,w,h),0,8);
        // Camera translation has the opposite sign; camera-relative points
        // must use their own displayed frame's origin exactly once.
        expect(dlssReproject(camera,camera,{-.1f,0,-5},point,w,h),8,0);
        expect(dlssReproject(camera,camera,{0,-.1f,-5},point,w,h),0,-8);
        // Deformation and nested instance transforms can change depth as well.
        expect(dlssReproject(camera,camera,{1,1,-4},{1,1,-5},w,h),-20,20);
        camera.horizontal_shift = .13f; camera.vertical_shift = -.07f;
        expect(dlssReproject(camera,camera,{.1f,.1f,-5},point,w,h),-8,8);
        // Jitter belongs to sampling, never to these unjittered projections.
        for (float jitter : {-.45f,0.f,.43f}) {
            const float3 current = {jitter*.01f,jitter*.01f,-5};
            const float3 previous = {current.x-.1f,current.y+.1f,-5};
            expect(dlssReproject(camera,camera,current,previous,w,h),-8,-8);
        }
        const auto rejected = dlssReproject(camera,camera,point,{0,0,1},w,h);
        if (!(rejected.x > 1.e8f && rejected.y > 1.e8f)) throw std::runtime_error("behind-camera history retained");
        ++checks;
        // Analytic mirror cases: a plane at z=-5 maps an object at z=-3
        // to virtual depth 7. Independently project object/plane motion.
        expect(dlssReflectionMotion(camera,camera,{.2f,0,-3},{0,0,-3},
            {0,0,-5},{0,0,-5},{0,0,1},{0,0,1},w,h),-80.f/7.f,0);
        expect(dlssReflectionMotion(camera,camera,{1,0,-3},{1,0,-3},
            {0,0,-4.9f},{0,0,-5},{0,0,1},{0,0,1},w,h),400.f/7.f-400.f/6.8f,0);
        expect(dlssReflectionMotion(camera,camera,{0,0,-3},{0,0,-3},
            {0,0,-5},{0,0,-5},{.6f,0,.8f},{0,0,1},w,h),400.f*1.92f/5.56f,0);
        const int motionChecks=checks;
        const auto rowMultiply=[](float4 p,const float *m) {
            return float4{p.x*m[0]+p.y*m[4]+p.z*m[8]+p.w*m[12],
                          p.x*m[1]+p.y*m[5]+p.z*m[9]+p.w*m[13],
                          p.x*m[2]+p.y*m[6]+p.z*m[10]+p.w*m[14],
                          p.x*m[3]+p.y*m[7]+p.z*m[11]+p.w*m[15]};
        };
        for(float angle:{0.f,.45f,-.7f})for(bool shifted:{false,true}){
            CameraInfo c{};c.eye={1.2f,-.7f,3.6f};c.right={std::cos(angle),0,std::sin(angle)};
            c.front={std::sin(angle),0,-std::cos(angle)};c.up={0,1,0};
            c.width=.032f;c.height=.018f;c.focal_length=.02f;
            c.horizontal_shift=shifted?.13f:0.f;c.vertical_shift=shifted?-.07f:0.f;
            const auto matrices=xinxinoptix::dlssCameraMatrices(c);
            const auto origin=rowMultiply({c.eye.x,c.eye.y,c.eye.z,1},matrices.worldToView);
            if(std::fabs(origin.x)>.00001f||std::fabs(origin.y)>.00001f||std::fabs(origin.z)>.00001f||origin.w!=1)
                throw std::runtime_error("NGX row-vector camera origin mismatch");
            ++checks;
            // NGX's clip depth is [0,1], independently of the linear depth guide.
            for(float z:{.01f,1.e8f}){
                const auto clip=rowMultiply({0,0,-z,1},matrices.viewToClip);
                expect({clip.z/clip.w,clip.w},z==.01f?0.f:1.f,z);
            }
            for(float x:{-.2f,0.f,.25f})for(float y:{-.17f,0.f,.22f}){
                constexpr float depth=5.f;
                const float sx=x*depth*c.width/c.focal_length,sy=y*depth*c.height/c.focal_length;
                const float4 point={c.eye.x+depth*c.front.x+sx*c.right.x+sy*c.up.x,
                                    c.eye.y+depth*c.front.y+sx*c.right.y+sy*c.up.y,
                                    c.eye.z+depth*c.front.z+sx*c.right.z+sy*c.up.z,1};
                const auto clip=rowMultiply(rowMultiply(point,matrices.worldToView),matrices.viewToClip);
                expect({(.5f+.5f*clip.x/clip.w)*w,(.5f+.5f*clip.y/clip.w)*h},
                       (.5f+x-c.horizontal_shift)*w,(.5f-y+c.vertical_shift)*h);
            }
        }
        const int matrixChecks=checks-motionChecks;
        expectReflectance(dlssDisneySpecularF0({1,0,0},0,.5f),{.02f,.02f,.02f},1.e-6f);
        expectReflectance(dlssDisneySpecularF0({.8f,.4f,.2f},1,0),{.8f,.4f,.2f},1.e-6f);
        expectReflectance(dlssDisneySpecularF0({.8f,.4f,.2f},.5f,.5f),{.41f,.21f,.11f},1.e-6f);
        expectReflectance(dlssSpecularAlbedo({0,0,0},.7f,.3f),{0,0,0},1.e-6f);
        for(float roughness:{.1f,.35f,.7f,1.f})for(float noV:{.15f,.5f,1.f})for(float f0:{.04f,.8f}){
            const float expected=float(integrateSpecular(roughness,noV,f0));
            expectReflectance(dlssSpecularAlbedo({f0,f0,f0},roughness,noV),{expected,expected,expected},.045f);
        }
        const auto mirror = dlssMaterialGuide({.5f,.5f,.5f},{.5f,.5f,.5f},0);
        expectReflectance(mirror.diffuse,{1.f/3,1.f/3,1.f/3},1.e-6f);
        expectReflectance(mirror.specular,{.5f,.5f,.5f},1.e-6f);
        expect({mirror.roughness,0},.5f,0);
        const auto rough = dlssMaterialGuide({.5f,.5f,.5f},{.5f,.5f,.5f},1);
        expectReflectance(rough.diffuse,{.5f,.5f,.5f},1.e-6f);
        expectReflectance(rough.specular,{0,0,0},1.e-6f);
        expect({rough.roughness,0},1,0);
        bool bounded=true;
        for(int r=0;r<=100;++r)for(int n=0;n<=100;++n){
            const auto value=dlssSpecularAlbedo({.8f,.65f,.25f},r/100.f,n/100.f);
            bounded &= std::isfinite(value.x)&&std::isfinite(value.y)&&std::isfinite(value.z)&&
                value.x>=0&&value.y>=0&&value.z>=0&&value.x<=1&&value.y<=1&&value.z<=1;
        }
        if(!bounded)throw std::runtime_error("unbounded DLSS specular albedo");
        ++checks;
        std::cout << "PASS: " << motionChecks << " DLSS reprojection checks, " << matrixChecks
                  << " NGX camera matrix checks, " << checks-motionChecks-matrixChecks
                  << " reflectance checks (including 24 numerical GGX integrals)\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
