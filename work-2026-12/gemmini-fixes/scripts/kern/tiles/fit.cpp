#include "tilecost.h"
#include <cstdio>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>
struct Pt { std::string n; int64_t M,N,K; int out; int64_t I,J,Q; double y; int cv; };
std::vector<Pt> v; std::map<std::string, std::vector<int>> g;
double loss(const P &p, bool show) {
  std::vector<double> t(v.size()); double e2 = 0, sum = 0, mx = 0; int ne = 0;
  for (size_t i = 0; i < v.size(); ++i) { auto &a = v[i]; t[i] = tilecost(a.M,a.N,a.K,a.out,a.I,a.J,a.Q,p); if (!a.cv) { double e = std::log(t[i]/a.y); e2 += e*e; ++ne; } }
  for (auto &[n, ix] : g) { int b = ix[0], q = ix[0]; for (int i : ix) { if (v[i].y < v[b].y) b = i; if (t[i] < t[q]) q = i; }
    double r = v[q].y / v[b].y - 1; sum += r; mx = std::max(mx, r);
    if (show) printf("%-22s pick %ldx%ldx%ld regret %.1f%% (best %ldx%ldx%ld) model/measured %.2f\n", n.c_str(), v[q].I,v[q].J,v[q].Q,100*r,v[b].I,v[b].J,v[b].Q,t[q]/v[q].y); }
  if (show) printf("rms log error %.3f mean regret %.2f%% max %.1f%%\n", std::sqrt(e2/ne), 100*sum/g.size(), 100*mx);
  return 2*std::sqrt(e2/ne) + 3*sum/g.size() + mx;
}
int main(int c, char **a) {
  FILE *f = fopen("points.txt","r"); char n[99]; Pt x; if (!f || fscanf(f, "%*[^\n]") < 0) return 1;
  while (fscanf(f,"%98s %ld %ld %ld %d %ld %ld %ld %lf %d",n,&x.M,&x.N,&x.K,&x.out,&x.I,&x.J,&x.Q,&x.y,&x.cv)==10) { x.n=n; g[n].push_back(v.size()); v.push_back(x); }
  if (c == 7) { P p{atof(a[1]),atof(a[2]),atof(a[3]),atof(a[4]),atof(a[5]),atof(a[6])}; loss(p,true); return 0; }
  std::mt19937 rng(1); std::uniform_real_distribution<> u(0,1); std::normal_distribution<> z;
  double lo[]={2,2,0,1,0,0}, hi[]={9,12,12,1.8,600,1}; double bl=1e9; P bp;
  for (int r = 0; r < 5; ++r) { double q[6]; for (int i=0;i<6;++i) q[i]=lo[i]+u(rng)*(hi[i]-lo[i]); auto L=[&](double*w){return loss(P{w[0],w[1],w[2],w[3],w[4],w[5]},false);};
    double l=L(q), st=.25; for (int it=0; it<500; ++it) { double w[6]; for (int i=0;i<6;++i) w[i]=std::clamp(q[i]+(u(rng)<.4)*z(rng)*st*(hi[i]-lo[i]),lo[i],hi[i]); double m=L(w); if (m<l) { l=m; std::copy(w,w+6,q); } if (it%80==79) st*=.6; }
    printf("%.4f  l %.2f s %.2f b %.2f h %.2f o %.0f w %.2f\n", l,q[0],q[1],q[2],q[3],q[4],q[5]); if (l<bl) { bl=l; bp=P{q[0],q[1],q[2],q[3],q[4],q[5]}; } }
  loss(bp,true); }
