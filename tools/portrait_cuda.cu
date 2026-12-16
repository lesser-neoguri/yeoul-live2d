// Native portrait preview. One warp per triangle. Atlas UVs use texel centres.
// Each drawable claims a pixel once even on a shared edge or a folded surface.
__device__ inline float4 pm(uchar4 p) {
    float a=p.w*(1.f/255.f);
    return make_float4(p.x*a,p.y*a,p.z*a,a);
}
__device__ inline unsigned char byte255(float x) {
    return (unsigned char)__float2int_rn(fminf(255.f,fmaxf(0.f,x)));
}
__device__ inline uchar4 straight(float4 p) {
    float k=p.w>1.e-7f ? 1.f/p.w : 0.f;
    return make_uchar4(byte255(p.x*k),byte255(p.y*k),byte255(p.z*k),byte255(255.f*p.w));
}
__device__ inline float4 mix4(float4 a,float4 b,float u) {
    return make_float4(a.x+u*(b.x-a.x),a.y+u*(b.y-a.y),a.z+u*(b.z-a.z),a.w+u*(b.w-a.w));
}
extern "C" __global__ void halve(const uchar4* src,uchar4* dst,int w,int h) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=w*h) return;
    int a=4*w*(k/w)+2*(k%w),b=a+2*w;
    dst[k]=straight(mix4(mix4(pm(src[a]),pm(src[a+1]),.5f),
                         mix4(pm(src[b]),pm(src[b+1]),.5f),.5f));
}
__device__ inline float4 tap(const uchar4* tex,int w,int h,float u,float v,int level) {
    for(int i=0;i<level;i++) { tex+=w*h; w>>=1; h>>=1; }
    float x=fminf(w-1.f,fmaxf(0.f,u*w-.5f));
    float y=fminf(h-1.f,fmaxf(0.f,v*h-.5f));
    int cx=(int)x,cy=(int)y;
    int a=cy*w+cx,b=a+(cx+1<w),s=(cy+1<h)*w;
    return mix4(mix4(pm(tex[a]),pm(tex[b]),x-cx),mix4(pm(tex[a+s]),pm(tex[b+s]),x-cx),y-cy);
}
extern "C" __global__ void paint(
    const float2* pos,const float2* uv,const int3* indices,const uchar4* tex,
    int tw,int th,int max_level,int count,int w,int h,int tag,int first,
    const float* opacities,int item,int mask,int flags,int clip,
    unsigned int* stamp,float4* bg,float* stencil) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int i=tid>>5;
    float opacity=opacities[item];
    if(i>=count || (mask<0 && opacity<=0.f))return;
    int3 p=indices[i];
    float2 a=pos[p.x],b=pos[p.y],c=pos[p.z];
    int left=max(0,__float2int_ru(fminf(a.x,fminf(b.x,c.x))));
    int top=max(0,__float2int_ru(fminf(a.y,fminf(b.y,c.y))));
    int nx=min(w-1,__float2int_rd(fmaxf(a.x,fmaxf(b.x,c.x))))-left+1;
    int ny=min(h-1,__float2int_rd(fmaxf(a.y,fmaxf(b.y,c.y))))-top+1;
    float det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
    if(nx<1 || ny<1 || fabsf(det)<1.e-10f)return;
    float inv=1.f/det;
    unsigned int id=tag+count-i;
    float2 A=uv[p.x],B=uv[p.y],C=uv[p.z];
    float area=fabsf(((B.x-A.x)*(C.y-A.y)-(C.x-A.x)*(B.y-A.y))*tw*th*inv);
    float lod=first || area<1.42f ? 0.f : fminf((float)max_level,.5f*log2f(area)-.25f);
    int mips=(int)lod;
    int n=w*h;
    for(int q=tid&31;q<nx*ny;q+=32){
        int x=left+q%nx, y=top+q/nx;
        int k=x+w*y;
        if(!first && stamp[k]!=id)continue;
        float r=((b.y-c.y)*(x-c.x)+(c.x-b.x)*(y-c.y))*inv;
        float s=((c.y-a.y)*(x-c.x)+(a.x-c.x)*(y-c.y))*inv,t=1.f-r-s;
        if(first){
            if(fminf(r,fminf(s,t))>=-1.e-6f) atomicMax(stamp+k,id);
            continue;
        }
        float u=A.x*r+B.x*s+C.x*t,v=A.y*r+B.y*s+C.y*t;
        float4 src=tap(tex,tw,th,u,v,mips);
        if(lod>mips)src=mix4(src,tap(tex,tw,th,u,v,mips+1),lod-mips);
        if(mask>=0){
            // Build a union per unique clipping group. One head can have
            // dozens of strands sharing the same mask on all its shadows.
            float a=byte255(src.w*255.f)*(1.f/255.f);
            stencil[mask*n+k]+=a*(1.f-stencil[mask*n+k]);
            continue;
        }
        float gain=opacity;
        if(clip>=0){
            float a=stencil[clip*n+k];
            gain*=(flags & 1) ? 1.f-a : a;
        }
        if(src.w*gain<=0.f) continue;
        // Distance to each real, deformed triangle edge in output pixels.
        // Shade before blending, so hidden pieces, masks and transparent
        // hair margins never gain a diagnostic outline of their own.
        if(flags>>1){
            float px=fabsf(det)/float(flags>>1);
            float dr=px*rsqrtf(fmaxf(1.e-8f,(b.x-c.x)*(b.x-c.x)+(b.y-c.y)*(b.y-c.y)));
            float ds=px*rsqrtf(fmaxf(1.e-8f,(c.x-a.x)*(c.x-a.x)+(c.y-a.y)*(c.y-a.y)));
            float dt=px*rsqrtf(fmaxf(1.e-8f,(a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y)));
            float edge=fminf(r*dr,fminf(s*ds,t*dt));
            // Sub-pixel cells would otherwise turn into a solid tint.
            float density=fminf(1.f,.28f*fminf(dr,fminf(ds,dt)));
            float alpha=.83f*density*fminf(1.f,fmaxf(0.f,(.74f-edge)*1.76f));
            float light=fminf(1.f,(src.x+2.f*src.y+src.z)/(840.f*src.w));
            float4 ink=make_float4((77.f-76.f*light)*src.w,(252.f-152.f*light)*src.w,
                                   (224.f-71.f*light)*src.w,src.w);
            src=mix4(src,ink,alpha);
        }
        float4 d=bg[k];
        float keep=1.f-src.w*gain;
        bg[k]=make_float4(src.x*gain+d.x*keep,src.y*gain+d.y*keep,
                          src.z*gain+d.z*keep,src.w*gain+d.w*keep);
    }
}
extern "C" __global__ void resolve(const float4* src,uchar4* target,int w,int h,int ss) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int a=(i/w)*ss*ss*w+(i%w)*ss;
    float4 c=src[a];
    if(ss==2)c=mix4(mix4(c,src[a+1],.5f),mix4(src[a+2*w],src[a+2*w+1],.5f),.5f);
    target[i]=straight(c);
}
// BGR composite for the live JPEG encoder. Keep coverage premultiplied right
// up to the final sample to avoid a fringe against a contrasting backdrop.
extern "C" __global__ void backdrop(const float4* src,uchar3* out,int w,int h,int ss,
                                     int red,int green,int blue) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int a=(i/w)*ss*ss*w+(i%w)*ss;
    float4 c=src[a];
    if(ss==2)c=mix4(mix4(c,src[a+1],.5f),mix4(src[a+2*w],src[a+2*w+1],.5f),.5f);
    out[i]=make_uchar3(byte255(c.z+(1.f-c.w)*blue),byte255(c.y+(1.f-c.w)*green),
                       byte255(c.x+(1.f-c.w)*red));
}
