#include <cstdint>
#include <vector>
#include <algorithm>
extern "C" void simulate(const int64_t* t,const double* s,int n,const int64_t* e,int ne,double thr,int silence,int match,int64_t* out,int64_t* leads){
  std::fill(out,out+8,0); out[0]=n; out[4]=ne;
  std::vector<char> used(ne,0); int64_t last=-1000000000;
  for(int j=0;j<ne;j++){
    auto it=std::lower_bound(t,t+n,e[j]-match);
    if(it!=t+n && *it<e[j])out[5]++;
  }
  for(int i=0;i<n;i++)if(s[i]>=thr && t[i]-last>=silence){
    last=t[i];out[1]++;
    int j=std::lower_bound(e,e+ne,t[i]+1)-e;
    for(;j<ne && e[j]<=t[i]+match;j++)if(!used[j]){
      used[j]=1;leads[out[2]++]=e[j]-t[i];break;
    }
  }
  out[3]=out[1]-out[2];out[6]=out[2];
}
