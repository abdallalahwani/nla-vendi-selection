#include <algorithm>
#include <vector>
#include <cmath>
extern "C" void dlaed4_(int*,int*,double*,double*,double*,double*,double*,int*);
static double h(double d){return d>0?d*std::log(d):0;}
extern "C" int solve(int n,int m,double *e,double *w,int *order,double *lb,double *cache,int *winner,double *best){
 std::vector<double> z(m+2),delta(m+2),d(m+2);
 int count=0;
 for(int a=0;a<n;++a){
   int j=order[a]; if(lb[j]>*best+1e-9) break;
   double x=0; for(int b=0;b<m;++b)x+=w[j*m+b];
   int r=0;
   if(1-x>1e-13){d[0]=0;z[0]=std::sqrt(1-x);r++;}
   for(int b=0;b<m;++b){
      double val=w[j*m+b]; if(val<1e-22)continue;
      if(r && e[b]-d[r-1]<1e-13)z[r-1]=std::hypot(z[r-1],std::sqrt(val));
      else{d[r]=e[b];z[r]=std::sqrt(val);r++;}
   }
   double rho=0;for(int b=0;b<r;++b)rho+=z[b]*z[b];
   for(int b=0;b<r;++b)z[b]/=std::sqrt(rho);
   double score=0;
   for(int i=1;i<=r;++i){
     double lam=0;int info=0;
     dlaed4_(&r,&i,d.data(),z.data(),delta.data(),&rho,&lam,&info);
     if(info || !std::isfinite(lam))return -99;
     score+=h(lam)-h(d[i-1]);
   }
   if(score+1e-9<lb[j])return -100;
   count++;
   cache[j]=score;
   if(score<*best){*winner=j;*best=score;}
 }
 return count;
}
