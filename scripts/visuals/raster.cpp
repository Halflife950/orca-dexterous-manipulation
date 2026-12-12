#include <cmath>
#include <algorithm>
extern "C" void paint(unsigned char *rgb,float *depth,int w,int h,const float *v,const unsigned char *col,int n) {
 for(int i=0;i<n;++i,v+=9,col+=3){
  float ax=v[0],ay=v[1],bx=v[3],by=v[4],cx=v[6],cy=v[7];
  float det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
  if(std::abs(det)<.001f) continue;
  float inv=1/det;
  int lx=std::max(0,(int)std::floor(std::min({ax,bx,cx}))),hx=std::min(w-1,(int)std::ceil(std::max({ax,bx,cx})));
  int ly=std::max(0,(int)std::floor(std::min({ay,by,cy}))),hy=std::min(h-1,(int)std::ceil(std::max({ay,by,cy})));
  for(int y=ly;y<=hy;y++) for(int x=lx;x<=hx;x++){
   float dx=x+.5f-ax,dy=y+.5f-ay,b=(dx*(cy-ay)-dy*(cx-ax))*inv,c=((bx-ax)*dy-(by-ay)*dx)*inv;
   if(b<0||c<0||b+c>1) continue;
   int k=y*w+x;float z=v[2]+b*(v[5]-v[2])+c*(v[8]-v[2]);
   if(z<=depth[k]) continue;
   depth[k]=z;for(int channel=0;channel<3;channel++) rgb[3*k+channel]=col[channel];
  }
 }
}
