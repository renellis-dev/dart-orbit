// Discovery (v8a) for meow-ai-arena episode 11 (boomerang). Challenger's search core + a small neural net that nowcasts
// the opponent's present position through the 4-step observation delay + the HOLD rule (keep the dart while my floor
// outlives the opponent's). Duel and four-player. Single file, #include "dart.hpp". Internal identifiers still use the
// project's old working name "hunch".
// This is the ladder version (arena.meowllm.top/rank/boomerang, bot "Discovery"): the nowcast net's weights are
// weight-shared codebooks (layer 1 4-bit, layer 2 6-bit per row, fine-tuned with the assignments fixed) packed 20 bits per
// character as code points U+10000..U+10FFFF, to fit the 262,144-character source cap. Same strength as the float32
// original (bots/discovery_v8a_float.cpp) on 720 local games vs 12 official AIs: 85.9% vs 86.7%.
#include "dart.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
static bool& hunch_nolag_ref() { static bool f = false; return f; }
static bool hunch_nolag() { return hunch_nolag_ref(); }
struct HunchNN { bool valid = false; double x = 0, y = 0, vx = 0, vy = 0, prior = 0.24; int mode = 1; double m0x = 0, m0y = 0, mixx = 0, mixy = 0, nnw = 0, kappa = 4.8; };
static HunchNN& hunch_nn() { static HunchNN h; return h; }
#pragma push_macro("DART_MAIN")
#undef DART_MAIN
#define DART_MAIN(T)
// ---- inlined frozen_m.inc ----
// Challenger (e5_1), tuning flags baked in
#define LEAD 240
#define CORE_L 1.2
#define LEAD_D 70
#define CORE_L_D 1.2
#define THR_D 0.15
#define DASH_D 1.5
#define BLK_D 1.5
#define PW 1.6
#define THR_F 0.05
#define INTERCEPT 1
#define SELECTIVITY 0.28
#define FFA_TARGET 1
#define REC_W 2.5
#define RECALL_B 3.0
#define REC_FLOOR 1.0
#define REC_DO 1
#define DUO 1
/*
 * Open-book challenger for meow-ai-arena episode 11.
 * Derived from the public GPT-6.2 Astra submission at 794b1c7750e7.
 * Upstream: https://github.com/chen-006/meow-ai-arena
 *
 * Duel: budget the loss of a held dart and favor safe ground as the arena
 * shrinks. Reward kicks that leave the opponent in a pit.
 * Four players: avoid the second nearby enemy and account for the extra
 * exposure incurred while throwing.
 *
 * MIT License
 *
 * Copyright (c) 2026 meow-ai-arena contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "dart.hpp"
#include <cstdlib>
// Denial knobs (duel): DENY_T raises the throw threshold while the focus is unarmed; DENY_G scales the
// "stand guard over the enemy's grounded dart" term and extends it to rising / recalled darts.
static double denyKnob(const char*,double d) { return d; }
static const double DENY_T=denyKnob("DENY_T",0.2), DENY_G=denyKnob("DENY_G",1.), DENY_P=denyKnob("DENY_P",0.), DENY_A=denyKnob("DENY_A",0.4), BLKM=denyKnob("BLKM",1.5), DENY_M=denyKnob("DENY_M",0.), KEEP_R=denyKnob("KEEP_R",2.55), KEEP_W=denyKnob("KEEP_W",1.55), RANGE_A=denyKnob("RANGE_A",4.0), EVADE_W=denyKnob("EVADE_W",0.), SPACE_W=denyKnob("SPACE_W",0.), SPACE_R=denyKnob("SPACE_R",6.0), DSH=denyKnob("DSH",3), FRE=denyKnob("FRE",1.), DSHP=denyKnob("DSHP",0.), PC0=denyKnob("PC0",0.55), PF0=denyKnob("PF0",0.09), PCN=denyKnob("PCN",4.), PFN=denyKnob("PFN",30.), DSHDBG=denyKnob("DSHDBG",0.), DEFL=denyKnob("DEFL",0.), PITK=denyKnob("PITK",1.), SLK=denyKnob("SLK",0.), SLL=denyKnob("SLL",0.), ROLL_W=denyKnob("ROLL_W",0.25), ROLL_K=denyKnob("ROLL_K",8.), ROLL_M=denyKnob("ROLL_M",10), ROLL_D=denyKnob("ROLL_D",7500.), ROLL_S=denyKnob("ROLL_S",5.), ROLL_P=denyKnob("ROLL_P",0.), ROLL_F=denyKnob("ROLL_F",0.), FFA_T=denyKnob("FFA_T",0.15), FFA_DSH=denyKnob("FFA_DSH",3), ROLL_H=denyKnob("ROLL_H",11.), ROLL_T=denyKnob("ROLL_T",2950), ROLL_X=denyKnob("ROLL_X",0.), ROLL_A=denyKnob("ROLL_A",3.), ROLL_NA=denyKnob("ROLL_NA",0.), DSL_P=denyKnob("DSL_P",0.), DSL_F=denyKnob("DSL_F",0.), DSL_D=denyKnob("DSL_D",0.), ROLL_WIN=denyKnob("ROLL_WIN",0.), HOLD_R=denyKnob("HOLD_R",0.5), HOLD_T=denyKnob("HOLD_T",70), HOLD_M=denyKnob("HOLD_M",30.);
#define committedSt(st) ((st)==S_DASH || (st)==S_SLASH || (st)==S_SLASHED)
#ifndef INTERCEPT
#define INTERCEPT 0
#endif
#ifndef SELECTIVITY
#define SELECTIVITY 0.0
#endif
#ifndef FFA_TARGET
#define FFA_TARGET 0
#endif
#ifndef THR_D
#define THR_D 0.
#endif
#ifndef DASH_D
#define DASH_D 0.
#endif
#ifndef CATCH_F
#define CATCH_F 1.4
#endif
#ifndef DUO
#define DUO 0
#endif
#ifndef THR_F
#define THR_F 0.
#endif
#ifndef HZN
#define HZN 13
#endif
#ifndef BUD
#define BUD 62000
#endif
#ifndef LEAD
#define LEAD 70
#endif
#ifndef CORE_0
#define CORE_0 0.25
#endif
#ifndef CORE_L
#define CORE_L 0.64
#endif
#ifndef LEAD_D
#define LEAD_D LEAD
#endif
#ifndef CORE_L_D
#define CORE_L_D CORE_L
#endif
#ifndef COMMIT_W
#define COMMIT_W 0.0
#endif
#ifndef COMMIT_WF
#define COMMIT_WF 0.0
#endif
#ifndef TFIX
#define TFIX 0
#endif
#ifndef REC_DO
#define REC_DO 0
#endif
#ifndef REC_W
#define REC_W 1.0
#endif
#ifndef RECALL_B
#define RECALL_B 0.0
#endif
#ifndef REC_FLOOR
#define REC_FLOOR 0.0
#endif
#ifndef PW
#define PW 0.
#endif
#ifndef BLK_D
#define BLK_D 1.
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

using namespace dart;
using std::array;
using std::vector;

namespace {
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y}; }
    Vec operator*(double k) const { return {x*k,y*k}; }
    double dot(Vec b) const { return x*b.x+y*b.y; }
    double sq() const { return dot(*this); }
    double len() const { return std::sqrt(sq()); }
    Vec unit(double length = 1) const { double l=len(); return l>0.00001 ? *this*(length/l) : Vec{}; }
    Vec left() const { return {-y,x}; }
};
Vec vec(i64 x,i64 y) { return {double(x),double(y)}; }
Vec pos(const Player& p) { return vec(p.x,p.y); }
Vec vel(const Player& p) { return vec(p.vx,p.vy); }
Vec pos(const Dart& d) { return vec(d.x,d.y); }
double sat(double a) { return std::clamp(a,0.0,1.0); }
i64 ir(double x) { return (i64)std::round(x); }
double segmentSq(Vec a,Vec b) {
    Vec d=b-a;
    double u=-a.dot(d);
    if(u<=0) return a.sq();
    double dd=d.sq();
    if(u>=dd) return b.sq();
    return (a+d*(u/dd)).sq();
}
constexpr int FUTURE=HZN+9, HORIZON=HZN, MODES=12, HIST=80;
constexpr double PI=3.14159265358979323846;
struct Body {
    i64 x=0,y=0,vx=0,vy=0,ax=0,ay=0;
    int st=S_FREE, timer=0;
    Body()=default;
    explicit Body(const Player& p):x(p.x),y(p.y),vx(p.vx),vy(p.vy),ax(p.ax),ay(p.ay),st((int)p.st),timer((int)p.timer){}
    Vec point() const { return vec(x,y); }
    Vec speed() const { return vec(vx,vy); }
};
struct Terrain {
    Map map;
    vector<float> room, core;
    vector<char> wallNear;
    vector<int> wallPrefix;
    bool wallsInBox(int x0,int y0,int x1,int y1) const {
        int stride=map.nx+1;
        x0=std::clamp(x0,0,map.nx); y0=std::clamp(y0,0,map.ny);
        x1=std::clamp(x1+1,0,map.nx); y1=std::clamp(y1+1,0,map.ny);
        return wallPrefix[y1*stride+x1]-wallPrefix[y1*stride+x0]
             - wallPrefix[y0*stride+x1]+wallPrefix[y0*stride+x0] > 0;
    }
    struct Edge { int to; float meters; };
    vector<vector<Edge>> edges;
    vector<float> brush;
    vector<char> usable;
    int index(int x,int y) const { return y*map.nx+x; }
    int index(Vec p) const {
        return index(std::clamp(int(p.x/CELL),0,map.nx-1),std::clamp(int(p.y/CELL),0,map.ny-1));
    }
    double sample(const vector<float>& values,Vec p) const {
        double gx=std::clamp(p.x/CELL-0.5,0.0,double(map.nx-1));
        double gy=std::clamp(p.y/CELL-0.5,0.0,double(map.ny-1));
        int x=int(gx),y=int(gy), xx=std::min(x+1,map.nx-1), yy=std::min(y+1,map.ny-1);
        double a=gx-x,b=gy-y;
        return (1-a)*((1-b)*values[index(x,y)]+b*values[index(x,yy)])
            + a*((1-b)*values[index(xx,y)]+b*values[index(xx,yy)]);
    }
};
struct Past {
    Player me;
    Dart dart;
    Action action;
};
struct Line {
    Vec a,b;
    bool on=false;
};
struct Threat {
    array<Line,HORIZON> s{};
    double weight=0;
    bool known=false, returning=false;
    int owner=-1;
    int signal=0;
    int view=-1;      // speculative throw: step (relative to now) of our state the shooter sees when deciding; -1 = already in the past
};
struct Model {
    array<Body,FUTURE+1> b{};
    array<Body,MAX_DELAY+1> history{};
    double w=0;
};
struct Forecast {
    int time=-1000, context=0;
    Vec location;
    array<array<Vec,3>,MODES> point{};
};
struct Learning {
    array<Forecast,HIST> record{};
    double success[5][MODES]{};
    array<double,6> aimSkill{};
    int shots=0, lastShot=-1000;
    int parries=0,lastParry=-1000;
    int thrownAt=0;
    double oc=0,tc=0,of=0,tf=0; long long pst=-1; bool pready=false, pseen=false;   // throw opportunities / starts by what the shooter saw (committed vs free)
    int thrownUn=0;   // our throws while this target was unarmed (in a duel, each one that did not end the game missed)
};
struct Fog {
    int entry=-10000,phase=-1;
    vector<float> reach;
    array<Vec,4> center{};
    array<double,4> weight{};
    double spread=0;
};
struct Evasion {
    array<Vec,FUTURE+1> point{};
};
struct Person {
    Player observed;
    array<Model,MODES> model;
    double confidence=1, dist=0;
    double occupied=0;
    bool enemy=false, active=false, hand=false;
    int ready=100;
    array<array<Evasion,4>,MODES> evade{};
};
struct Rush {
    Vec center,aim,heading;
    double weight;
    int owner, time;
};
struct Route {
    Vec move, aim;
    int action=A_NONE;
    double value=-1e20;
    int follow=-1;
    int parry=-1;
    int turn=-1;
    Vec after{};
};

struct Bot {
    const GameInfo* gi=nullptr;
    const Config* c=nullptr;
    const Obs* obs=nullptr;
    vector<Terrain> terrain;
    array<Vec,32> compass{};
    array<Past,HIST> history{};
    array<Player,MAXP> last{};
    array<int,MAXP> lastSeen{};
    array<Person,MAXP> people{};
    array<Learning,MAXP> learned{};
    array<Fog,MAXP> fog{};
    vector<Threat> threats;
    vector<Rush> rushes;
    int now=0, lag=0, seat=0, n=0, enemies=0, focus=-1; bool duo=false;
    Vec here, home, previousMove;
    double nearest=30000;
    double recovery=1;
    double pressure=0;
    vector<float> strategy;
    int strategyPhase=-1, strategyTime=-100, strategyDart=-1;
    vector<i64> kickDisplacement;
    struct Landing { int x=0, y=0, vx=0, vy=0, first=-1; bool fatal=false; };
    mutable array<Landing,4096> kickCache{};
    mutable int wallSlides=0;
    double flank=0;
    int blockedRun=0;
    array<int,MAXP> contactTime{};
    array<Vec,MAXP> contactPos{};
    double dartRadius=0;

    int phase(int t) const {
        if(t<c->col_start) return 0;
        return std::min(int(terrain.size())-1,1+int((t-c->col_start)/c->col_every));
    }
    const Terrain& land(int t) const { return terrain[phase(t)]; }
    bool pit(Vec p,int t) const { return cell_of_point(*c,gi->M(),ir(p.x),ir(p.y),t)==C_PIT; }
    bool wall(Vec a,Vec b,int t) const {
        return wall_between(land(t).map,ir(a.x),ir(a.y),ir(b.x),ir(b.y));
    }
    bool pitBehind(Vec victim,Vec direction,int first) const {
        Vec v=direction.unit(c->kick_v);
        int vx=int(ir(v.x)),vy=int(ir(v.y)),x=int(ir(victim.x)),y=int(ir(victim.y));
        int last=first+int(c->kick_stun)-1;
        i64 ex=x+(vx<0?-1:1)*kickDisplacement[std::abs(vx)];
        i64 ey=y+(vy<0?-1:1)*kickDisplacement[std::abs(vy)];
        i64 pad=c->body_r+2;
        const Terrain& z=land(first);
        if(!z.wallsInBox(cell_index(std::min<i64>(x,ex)-pad),cell_index(std::min<i64>(y,ey)-pad),
                         cell_index(std::max<i64>(x,ex)+pad),cell_index(std::max<i64>(y,ey)+pad)))
            return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT;
        // Adjacent hypotheses share a landing estimate. Keep exact phase transitions distinct.
        int tx=int(rdiv(x,40)),ty=int(rdiv(y,40)),ux=int(rdiv(vx,8)),uy=int(rdiv(vy,8));
        int terrainKey=phase(first)==phase(last)?phase(first):-1-first;
        unsigned key=unsigned(tx)*23981u+unsigned(ty)*17077u+unsigned(ux)*1031u+unsigned(uy)*733u+unsigned(terrainKey);
        Landing& cached=kickCache[(key^(key>>13))%kickCache.size()];
        if(cached.first==terrainKey && cached.x==tx && cached.y==ty && cached.vx==ux && cached.vy==uy) return cached.fatal;
        if(wallSlides>=70) return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT && !wall(victim,vec(ex,ey),first);
        ++wallSlides;
        Body b; b.x=x; b.y=y; b.vx=vx; b.vy=vy; b.st=S_STUN; b.timer=int(c->kick_stun);
        for(int t=first;t<=last;++t) advance(b,{},t);
        cached={tx,ty,ux,uy,terrainKey,pit(b.point(),last)};
        return cached.fatal;
    }
    bool kickProtected(const Body& b) const {
        return b.st==S_STUN || (b.st==S_FREE && b.timer>0);
    }
    void init(const GameInfo& game) {
        gi=&game; c=&gi->cfg; seat=gi->seat; n=gi->n;
        dartRadius=c->body_r+c->dart_r;
        kickDisplacement.resize(c->kick_v+1);
        for(int initial=0;initial<=c->kick_v;++initial) {
            i64 speed=initial, distance=0;
            for(int j=0;j<c->kick_stun && speed;++j) {
                distance+=speed;
                speed=rdiv(speed*c->kick_keep,1000);
            }
            kickDisplacement[initial]=distance;
        }
        for(int i=0;i<32;++i) compass[i]={std::cos(2*PI*i/32),std::sin(2*PI*i/32)};
        const Map& base=gi->M();
        terrain.resize(base.nwave+1);
        Vec sum{}; double total=0;
        for(int y=0;y<base.ny;++y) for(int x=0;x<base.nx;++x) {
            if(base.wave(x,y)<0 && (base.at(x,y)==C_GRASS || base.at(x,y)==C_FLOOR)) {
                sum=sum+vec(cell_center(x),cell_center(y)); total++;
            }
        }
        home=total?sum*(1/total):vec(base.width()/2,base.height()/2);
        for(int f=0;f<=base.nwave;++f) makeTerrain(f);
        lastSeen.fill(-1000); contactTime.fill(-1000);
        for(int k=0;k<n;++k) {
            last[k].x=gi->spx[k]; last[k].y=gi->spy[k]; lastSeen[k]=0;
        }
        threats.reserve(140);
    }
    void makeTerrain(int f) {
        Terrain& z=terrain[f];
        const Map& base=gi->M();
        int t=f?int(c->col_start+(f-1)*c->col_every):0;
        z.map=live_map(*c,base,t);
        int nx=base.nx,ny=base.ny,N=nx*ny;
        z.room.resize(N); z.core.assign(N,1e5f); z.wallNear.resize(N);
        z.wallPrefix.assign((nx+1)*(ny+1),0);
        for(int y=0;y<ny;++y) {
            int row=0;
            for(int x=0;x<nx;++x) {
                row+=z.map.at(x,y)==C_WALL;
                z.wallPrefix[(y+1)*(nx+1)+x+1]=z.wallPrefix[y*(nx+1)+x+1]+row;
            }
        }
        vector<char> okay(N);
        using Node=std::pair<float,int>;
        std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
        for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
            int j=y*nx+x;
            Vec p=vec(cell_center(x),cell_center(y));
            int near=0;
            double minSq=3500*3500;
            for(int dy=-5;dy<=5;++dy) for(int dx=-5;dx<=5;++dx) {
                int cell=z.map.at(x+dx,y+dy);
                if(cell==C_WALL && std::abs(dx)<=2 && std::abs(dy)<=2) near=1;
                if(cell!=C_PIT && cell!=C_WALL) continue;
                double a=std::max(0.0,std::abs(dx)*double(CELL)-CELL*0.5);
                double b=std::max(0.0,std::abs(dy)*double(CELL)-CELL*0.5);
                minSq=std::min(minSq,a*a+b*b);
            }
            z.wallNear[j]=char(near); z.room[j]=float(std::sqrt(minSq));
            int cell=z.map.at(x,y);
            okay[j]=(cell==C_GRASS || cell==C_FLOOR);
            if(!okay[j]) continue;
            if(base.wave(x,y)<0) {
                float priority=float(0.13*(p-home).len() + 0.33*std::max(0.0,1300-z.room[j]*1.0));
                z.core[j]=priority; pq.push({priority,j});
            }
        }
        while(!pq.empty()) {
            auto [value,j]=pq.top(); pq.pop();
            if(value!=z.core[j]) continue;
            int x=j%nx,y=j/nx;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
                int k=(y+dy)*nx+x+dx;
                if(!okay[k]) continue;
                float cost=dx&&dy?707.f:float(CELL);
                if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=500;
                float nv=value+cost+(z.room[k]<300?85:0);
                if(nv<z.core[k]) { z.core[k]=nv; pq.push({nv,k}); }
            }
        }
        for(int j=0;j<N;++j) {
            if(z.core[j]>50000) {
                Vec p=vec(cell_center(j%nx),cell_center(j/nx));
                z.core[j]=float((p-home).len()+650);
            }
        }
        z.edges.resize(N); z.brush.resize(N); z.usable=okay;
        for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
            int j=y*nx+x;
            if(!okay[j]) continue;
            Vec from=vec(cell_center(x),cell_center(y));
            if(z.map.at(x,y)==C_GRASS) {
                int count=0;
                for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) count+=z.map.at(x+dx,y+dy)==C_GRASS;
                z.brush[j]=0.7f+0.3f*count/25.f;
            }
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
                int q=(y+dy)*nx+x+dx;
                if(!okay[q]) continue;
                float cost=(dx&&dy?1.4142f:1.f)*CELL/1000.f;
                if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=0.28f;
                if(z.wallNear[q] && circle_hits_wall(z.map,c->body_r,cell_center(x+dx),cell_center(y+dy))) cost+=0.52f;
                z.edges[j].push_back({q,cost});
            }
            double jump=c->dash_t*c->dash_v;
            for(int u=0;u<32;u+=2) {
                Vec end=from+compass[u]*jump;
                int xx=cell_index(ir(end.x)),yy=cell_index(ir(end.y));
                if(!base.inside(xx,yy) || !okay[yy*nx+xx]) continue;
                bool crosses=false,clear=true;
                for(int p=1;p<=6;++p) {
                    Vec v=from+compass[u]*(jump*p/6);
                    int tx=cell_index(ir(v.x)), ty=cell_index(ir(v.y));
                    crosses|=z.map.at(tx,ty)==C_PIT;
                    if(circle_hits_wall(z.map,c->body_r,ir(v.x),ir(v.y))) { clear=false; break; }
                }
                if(clear && crosses) z.edges[j].push_back({yy*nx+xx,2.45f});
            }
        }
    }

    void updateStrategy() {
        int f=phase(now), ds=int(obs->my_dart().st);
        if(focus>=0 && wall(here,prediction(focus,0).point(),now)) blockedRun=std::min(100,blockedRun+1);
        else blockedRun=std::max(0,blockedRun-6);
        flank=sat((blockedRun-24)/40.);
        if(strategyPhase==f && strategyDart==ds && now-strategyTime<7) return;
        strategyPhase=f; strategyDart=ds; strategyTime=now;
        const Terrain& z=terrain[f];
        int nx=z.map.nx,ny=z.map.ny,N=nx*ny;
        strategy.assign(N,-100);
        using Node=std::pair<float,int>;
        std::priority_queue<Node> pq;
        bool hand=ds==D_HAND;
        const double lead=duo?LEAD_D:LEAD, coreL=duo?CORE_L_D:CORE_L;
        double late=sat((now-c->col_start+lead)/(lead+40.));
        for(int i=0;i<N;++i) {
            if(!z.usable[i]) continue;
            int x=i%nx,y=i/nx; Vec p=vec(cell_center(x),cell_center(y));
            double q=-(CORE_0+coreL*late)*z.core[i]/1000+0.53*std::min(2.,z.room[i]/1000.);
            i64 fall=cell_fall_step(*gi,x,y);
            if(fall>=0) q-=12*sat((now+48+std::min(22.,(p-here).len()/c->run_v)-fall)/42.);
            double closest=100,second=100;
            for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
                double d=(p-prediction(k,2).point()).len()/1000.;
                if(d<closest) { second=closest; closest=d; } else second=std::min(second,d);
                if(people[k].ready<7) q-=(hand?0.75:1.35)*std::max(0.,3.9-d);
            }
            if(closest<90) {
                q-=(hand?0.46:0.17)*std::max(0.,closest-5.1);
                if(closest>c->see_r/1000.+0.15) q+=z.brush[i]*(hand?5.2:2.4);
            }
            if(focus>=0 && closest<9.1 && flank>0.10) {
                bool blocked=wall(p,prediction(focus,2).point(),now);
                if(hand && !blocked) q+=4.9*flank*sat((8.4-closest)/3.0);
                if(!hand && blocked && people[focus].ready<6) q+=2.7*flank*sat((8.6-closest)/3.0);
            }
            q-=0.86*std::max(0.,5.4-second);
            if(ds==D_GROUND || ds==D_RISE) q-=(duo || !REC_DO?REC_W:1.)*recovery*0.63*std::min(6.,(pos(obs->my_dart())-p).len()/1000.);
            strategy[i]=float(q); pq.push({float(q),i});
        }
        while(!pq.empty()) {
            auto [value,i]=pq.top(); pq.pop();
            if(value!=strategy[i]) continue;
            for(auto e:z.edges[i]) {
                float candidate=value-e.meters*0.54f;
                if(candidate>strategy[e.to]) { strategy[e.to]=candidate; pq.push({candidate,e.to}); }
            }
        }
        for(int i=0;i<N;++i) if(!z.usable[i]) {
            float v=-99;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                int x=i%nx+dx,y=i/nx+dy;
                if(z.map.inside(x,y) && z.usable[y*nx+x]) v=std::max(v,strategy[y*nx+x]);
            }
            strategy[i]=v-0.6f;
        }
    }
    void begin(Body& b,int act,Vec aim,bool hand) const {
        bool cancel=b.st==S_DASH && c->dash_slash && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t && act==A_MELEE;
        if(b.st!=S_FREE && !cancel && b.st!=S_RECALL) return;
        if(act==A_NONE) return;
        Vec dir=aim.unit(1000);
        b.ax=ir(dir.x); b.ay=ir(dir.y);
        if(act==A_DASH) { b.st=S_DASH; b.timer=int(c->dash_pre+c->dash_t+c->dash_post); }
        else if(act==A_THROW) { b.st=S_THROW; b.timer=int(c->throw_pre); }
        else if(act==A_MELEE) { b.st=hand?S_SLASH:S_KICK; b.timer=int(hand?c->slash_pre:c->kick_pre); }
        else if(act==A_RECALL && b.st!=S_RECALL) { b.st=S_RECALL; b.timer=int(c->recall_pre); }
    }
    // Simulate a single body with the same speed cap and wall slide as the referee.
    bool advance(Body& b,Vec move,int t) const {
        const Terrain& z=land(t);
        bool dash=b.st==S_DASH && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t;
        bool airborne=(dash && b.timer>c->dash_post+1) || (b.st==S_STUN && b.timer>1);
        i64 vx,vy;
        if(dash) {
            vx=rdiv(b.ax*c->dash_v,1000); vy=rdiv(b.ay*c->dash_v,1000);
        } else if(b.st==S_STUN) {
            vx=b.vx; vy=b.vy;
        } else {
            double speed=b.st==S_FREE?c->run_v:(b.st==S_THROW || b.st==S_THROWN)?c->run_v*c->throw_move/100.:0;
            Vec target=move*speed;
            vx=ir(target.x); vy=ir(target.y);
            i64 dx=vx-b.vx,dy=vy-b.vy;
            i64 q=dx*dx+dy*dy;
            if(q>=(c->acc+1)*(c->acc+1)) {
                i64 l=(i64)std::sqrt(double(q));
                vx=b.vx+rdiv(dx*c->acc,l); vy=b.vy+rdiv(dy*c->acc,l);
            }
        }
        if(z.wallNear[z.index(b.point())] || z.wallNear[z.index(vec(b.x+vx,b.y+vy))])
            move_body(z.map,c->body_r,b.x,b.y,vx,vy);
        else { b.x+=vx; b.y+=vy; }
        b.vx=vx; b.vy=vy;
        if(dash && b.timer==c->dash_post+1) {
            b.vx=rdiv(vx*c->run_v,c->dash_v); b.vy=rdiv(vy*c->run_v,c->dash_v);
        } else if(b.st==S_STUN) {
            b.vx=rdiv(vx*c->kick_keep,1000); b.vy=rdiv(vy*c->kick_keep,1000);
        }
        if(b.st!=S_FREE && b.st!=S_DEAD && --b.timer<=0) {
            if(b.st==S_THROW) { b.st=S_THROWN; b.timer=int(c->throw_post); }
            else if(b.st==S_SLASH) { b.st=S_SLASHED; b.timer=int(c->slash_post); }
            else if(b.st==S_KICK) { b.st=S_KICKED; b.timer=int(c->kick_post); }
            else { b.timer=b.st==S_STUN?1:0; b.st=S_FREE; }
        } else if(b.st==S_FREE && b.timer>0) --b.timer;
        return airborne || !pit(b.point(),t);
    }
    void predictStep(Body& b,Vec intent,int t) const {
        Body old=b;
        if(advance(b,intent,t)) return;
        // At a pit rim most opponents turn or stop. Preserve lock timers.
        if(old.st==S_FREE || old.st==S_THROW || old.st==S_THROWN) {
            Body bx=old,by=old;
            bool x=advance(bx,{intent.x,0},t), y=advance(by,{0,intent.y},t);
            if(x && (!y || (bx.point()-old.point()).sq()>(by.point()-old.point()).sq())) b=bx;
            else if(y) b=by;
            else { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
        } else { b.x=old.x; b.y=old.y; }
    }
    Vec selfAt(int t) const { return t>=now?here:pos(history[std::max(0,t)%HIST].me); }
    Player hiddenPlayer(int k,int t) {
        Player p=last[k];
        Vec old=pos(p),myPast=selfAt(t);
        int age=std::max(0,t-lastSeen[k]);
        Vec estimate=old+vel(p)*std::min(4,age);
        const Terrain& z=land(t); const Map& m=z.map; int N=m.nx*m.ny;
        Fog& f=fog[k];
        if(f.entry!=lastSeen[k] || f.phase!=phase(t)) {
            f.entry=lastSeen[k]; f.phase=phase(t); f.reach.assign(N,1e7f);
            using Node=std::pair<float,int>;
            std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
            double closest=1e20;
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx));
                closest=std::min(closest,(pt-old).len());
            }
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx)); double dist=(pt-old).len();
                if(dist<=std::max(closest+180.,double(c->run_v)+CELL*0.72)) {
                    f.reach[i]=float(dist); pq.push({float(dist),i});
                }
            }
            while(!pq.empty()) {
                auto [d,i]=pq.top(); pq.pop();
                if(d!=f.reach[i]) continue;
                for(auto edge:z.edges[i]) if(m.c[edge.to]==C_GRASS && edge.meters<1.35) {
                    float nd=d+edge.meters*1000;
                    if(nd<f.reach[edge.to]) { f.reach[edge.to]=nd; pq.push({nd,edge.to}); }
                }
            }
        }
        vector<std::pair<Vec,double>> locations;
        double minD=1e30,bestWeight=-1,reach=age*c->run_v+CELL*0.82;
        Vec likely=estimate,danger=estimate;
        for(int i=0;i<N;++i) {
            if(m.c[i]!=C_GRASS || f.reach[i]>reach) continue;
            Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
            double dist=(q-myPast).len();
            if(dist<c->see_r-CELL*0.59) continue;
            double stay=(q-estimate).len(), sigma=410+std::min(35,age)*47.;
            double w=0.20+0.78*std::exp(-stay/sigma)+0.85*std::exp(-std::abs(dist-4200)/2500)
                +0.48*std::exp(-z.core[i]/3300.);
            w*=0.12+0.88*sat((dist-c->see_r+CELL*0.65)/CELL);
            if(w>bestWeight) { bestWeight=w; likely=q; }
            if(dist<minD) { minD=dist; danger=q; }
            locations.push_back({q,w});
        }
        if(locations.empty()) {
            double err=1e30; Vec best=estimate;
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
                double v=(q-estimate).len()+5*std::max(0.,c->see_r-(q-myPast).len());
                if(v<err) {err=v; best=q;}
            }
            locations.push_back({best,1}); likely=danger=best;
        }
        f.center[0]=likely; f.center[1]=danger;
        for(int j=2;j<4;++j) {
            double best=-1;
            for(auto [q,w]:locations) {
                double d=1e30;
                for(int u=0;u<j;++u) d=std::min(d,(q-f.center[u]).sq());
                if(d*w>best) {best=d*w; f.center[j]=q;}
            }
        }
        for(int iter=0;iter<3;++iter) {
            array<Vec,4> sums{}; f.weight.fill(0);
            for(auto [q,w]:locations) {
                int idx=0;
                for(int j=1;j<4;++j) if((q-f.center[j]).sq()<(q-f.center[idx]).sq()) idx=j;
                sums[idx]=sums[idx]+q*w; f.weight[idx]+=w;
            }
            for(int i=0;i<4;++i) if(f.weight[i]) {
                Vec mean=sums[i]*(1/f.weight[i]); double best=1e30;
                for(auto [q,w]:locations) if((q-mean).sq()<best) {best=(q-mean).sq(); f.center[i]=q;}
            }
        }
        double total=0; for(double w:f.weight) total+=w;
        for(double& w:f.weight) w/=total;
        int central=0;
        for(int j=1;j<4;++j) if(f.weight[j]>f.weight[central]) central=j;
        std::swap(f.center[0],f.center[central]); std::swap(f.weight[0],f.weight[central]);
        f.spread=0;
        for(auto [q,w]:locations) f.spread+=(q-f.center[0]).len()*w/total;
        Vec h=f.center[0];
        p.x=ir(h.x); p.y=ir(h.y); p.vx=p.vy=0; p.st=S_FREE; p.timer=0; p.expose=0; p.cd=0;
        return p;
    }
    Vec priorAim(int policy,int seen,double travel) const {
        Vec base=selfAt(seen);
        const Player& self=history[seen%HIST].me;
        double lead=policy==0?0:policy==1?double(c->delay):policy==2?double(c->delay+c->throw_pre)+0.5*travel:
            double(c->delay+c->throw_pre)+travel;
        Vec v=vel(self);
        if(policy==4 && seen>=3) v=(base-selfAt(seen-3))*(1./3);
        if(v.len()>c->run_v) v=v.unit(c->run_v);
        if(self.st==S_DASH || self.st==S_STUN) {
            Body b(self);
            for(int j=0;j<int(lead+0.5) && b.st!=S_FREE;++j) predictStep(b,{},seen+j);
            return b.point();
        }
        return base+v*lead;
    }
    Vec modeledAim(Vec origin,int seen,double travel) const {
        const Past& own=history[seen%HIST];
        Vec start=pos(own.me),toward=(origin-start).unit();
        Vec drift=vel(own.me)*(1./c->run_v);
        if(drift.sq()>1) drift=drift.unit();
        Vec smooth=seen>=4?(start-selfAt(seen-4))*(1./(4*c->run_v)):drift;
        if(smooth.sq()>1) smooth=smooth.unit();
        Vec goal=own.dart.st==D_GROUND?(pos(own.dart)-start).unit():(home-start).unit();
        const array<Vec,7> motion={drift,Vec{},smooth,goal,toward,toward.left(),toward.left()*(-1)};
        const array<double,7> weight={0.22,0.18,0.19,0.13,0.12,0.08,0.08};
        array<Vec,7> positions{};
        Vec mean{};
        int len=std::clamp(int(std::round(c->delay+c->throw_pre+travel)),3,20);
        for(int m=0;m<7;++m) {
            Body b(own.me);
            for(int j=0;j<len;++j) {
                if(b.st==S_FREE && !motion[m].sq() && !b.vx && !b.vy) break;
                predictStep(b,motion[m],seen+j);
            }
            positions[m]=b.point(); mean=mean+b.point()*weight[m];
        }
        double best=-1; Vec result=mean;
        for(int m=-1;m<7;++m) {
            Vec target=m<0?mean:positions[m]; Vec axis=(target-origin).unit();
            double score=0;
            for(int i=0;i<7;++i) {
                double error=std::abs((positions[i]-origin).dot(axis.left()));
                score+=weight[i]*sat((dartRadius+325-error)/(dartRadius+180));
            }
            if(score>best) { best=score; result=target; }
        }
        return result;
    }
    void learnAim(int k,int r,const Player& p) {
        int when=r-int(c->throw_pre-p.timer);
        Learning& l=learned[k];
        if(p.st!=S_THROW || when<0 || l.lastShot==when) return;
        l.lastShot=when;
        int seen=std::max(0,when-int(c->delay));
        Vec origin=pos(p),dir=vec(p.ax,p.ay).unit(), personal=selfAt(seen);
        if((personal-origin).dot(dir)<0 || (personal-origin).len()>c->range+2200) return;
        double travel=(personal-origin).len()/(0.81*c->dart_v);
        array<double,6> errors{};
        for(int j=0;j<5;++j) errors[j]=std::abs((priorAim(j,seen,travel)-origin).dot(dir.left()));
        errors[5]=std::abs((modeledAim(origin,seen,travel)-origin).dot(dir.left()));
        if(*std::min_element(errors.begin(),errors.end())>1450) return;
        ++l.shots;
        for(int j=0;j<6;++j) {
            double likelihood=std::exp(-errors[j]/600);
            l.aimSkill[j]=0.65*l.aimSkill[j]+0.35*likelihood;
        }
    }
    void trackPeople() {
        const int r=now-lag;
        enemies=0; nearest=1e9; focus=-1;
        double minCost=1e30;
        for(int k=0;k<n;++k) {
            Person& e=people[k];
            e.active=k!=seat && obs->p[k].alive;
            e.enemy=!is_mate(*gi,k) && k!=seat;
            if(!e.active) continue;
            if(obs->p[k].vis) { e.observed=obs->p[k]; last[k]=e.observed; lastSeen[k]=r; }
            else e.observed=hiddenPlayer(k,r);
            e.confidence=obs->p[k].vis?1:0.93/(1+fog[k].spread/3600);
            e.hand=obs->d[k].st==D_HAND && e.observed.st!=S_THROW;
            e.ready=e.hand ? -lag : 100;
            if(obs->d[k].st==D_GROUND) {
                double need=(pos(e.observed)-pos(obs->d[k])).len()-c->pick_r;
                e.ready=int(std::ceil(std::max(0.,need)/c->run_v))-lag;
                if(need>3600) e.ready=100;
            }
            Player& p=e.observed;
            Learning& learning=learned[k];
            if(obs->p[k].vis) learnAim(k,r,p);
            if(obs->p[k].vis && (p.st==S_SLASH || p.st==S_SLASHED) && r-learning.lastParry>c->slash_post+c->slash_pre) {
                const Dart& ours=history[r%HIST].dart;
                if(dart_flying(ours.st) && (pos(ours)-pos(p)).len()<c->slash_reach+2*c->dart_v) {
                    ++learning.parries; learning.lastParry=r;
                }
            }
            Vec target=here;
            for(int j=0;j<n;++j) if(j!=seat && j!=k && gi->team[j]!=gi->team[k] && obs->p[j].alive && obs->p[j].vis &&
                (pos(obs->p[j])-pos(p)).sq()<(target-pos(p)).sq()) target=pos(obs->p[j]);
            Vec v=vel(p);
            Vec carry=v*(1.0/c->run_v);
            if(carry.sq()>1) carry=carry.unit();
            if((p.st==S_THROW || p.st==S_THROWN) && v.sq()>100) carry=v.unit();
            if(p.st==S_DASH) carry=vec(p.ax,p.ay).unit();
            Vec chase=(target-pos(p)).unit(), side=chase.left();
            Vec item=chase;
            if(obs->d[k].st==D_GROUND) item=(pos(obs->d[k])-pos(p)).unit();
            bool still=v.sq()<1600;
            Vec smooth=carry;
            if(r>=4 && learning.record[(r-4)%HIST].time==r-4) {
                smooth=(pos(p)-learning.record[(r-4)%HIST].location)*(1./(4*c->run_v));
                if(smooth.sq()>1) smooth=smooth.unit();
            }
            Vec radial=(home-pos(p)).unit();
            array<Vec,MODES> dir={carry,Vec{},chase,side,side*(-1),chase*(-1),item,(carry+chase*0.6).unit(),smooth,radial,chase,carry};
            array<double,MODES> w={0.24,0.12,0.10,0.055,0.055,0.045,0.045,0.07,0.16,0.07,0.04,0.0};
            const HunchNN& hn=hunch_nn(); bool nn=hn.valid && obs->p[k].vis && e.enemy && n==2;
            if(nn && hn.mode&1) w[11]=hn.prior;
            if(still) { w[0]=0.15; w[1]=0.24; }
            if(obs->d[k].st==D_GROUND) { w[6]+=0.24; w[0]*=0.75; w[2]*=0.5; }
            const int times[3]={4,8,13};
            int context=p.st==S_DASH || p.st==S_STUN ? 4:e.hand ? ((here-pos(p)).len()>7700?0:1):obs->d[k].st==D_GROUND?3:2;
            Forecast& forecast=learning.record[r%HIST];
            if(obs->p[k].vis && forecast.time!=r) {
                for(int u=0;u<3;++u) {
                    if(r<times[u]) continue;
                    const Forecast& old=learning.record[(r-times[u])%HIST];
                    if(old.time!=r-times[u]) continue;
                    for(int m=0;m<MODES;++m) {
                        double score=std::exp(-(old.point[m][u]-pos(p)).len()/(380+times[u]*46));
                        double& q=learning.success[old.context][m];
                        q+=0.04*(score-q);
                    }
                }
                forecast.time=r; forecast.context=context; forecast.location=pos(p);
            }
            for(int m=0;m<MODES;++m) w[m]*=std::exp(4.8*learning.success[context][m]);
            if(nn && hn.kappa>4.8) w[11]*=std::exp((hn.kappa-4.8)*(learning.success[context][11]-learning.success[context][0]));   // stronger evidence for the network mode
            if(!obs->p[k].vis) {
                array<double,4> group{};
                for(int m=0;m<MODES;++m) group[m%4]+=w[m];
                for(int m=0;m<MODES;++m) w[m]*=fog[k].weight[m%4]/group[m%4];
            }
            double sum=0; for(double a:w) sum+=a;
            for(int m=0;m<MODES;++m) {
                Model& model=e.model[m]; model.w=w[m]/sum;
                Body b(p);
                if(!obs->p[k].vis) { Vec q=fog[k].center[m%4]; b.x=ir(q.x); b.y=ir(q.y); }
                model.history[0]=b;
                for(int j=0;j<lag+FUTURE;++j) {
                    if(j==lag) model.b[0]=b;
                    Vec intent=dir[m];
                    if(m!=0 && m!=1 && m!=11 && j<2 && !still) intent=carry;
                    if(nn && (m==11 || (m==0 && (hn.mode&2)))) {   // learned present position/velocity as a motion hypothesis
                        if(j<lag) { Vec need=(Vec{hn.x,hn.y}-b.point())*(1.0/(lag-j)); intent=need*(1.0/c->run_v); }
                        else intent=Vec{hn.vx,hn.vy}*(1.0/c->run_v);
                        if(intent.sq()>1) intent=intent.unit();
                    }
                    if(m==6 && obs->d[k].st==D_GROUND) intent=(pos(obs->d[k])-b.point()).unit();
                    if(m==10 && !j && p.st==S_FREE && !p.cd && (target-pos(p)).len()<6300)
                        begin(b,A_DASH,(e.hand?chase:item),e.hand);
                    if((m==10 || m==2) && p.st==S_DASH && b.st==S_DASH && b.timer<=c->dash_post+c->dash_t-1 &&
                        b.timer>c->dash_post && (b.point()+b.speed()-target).len()<c->slash_reach) begin(b,A_MELEE,chase,e.hand);
                    predictStep(b,intent,r+j);
                    if(obs->p[k].vis) for(int u=0;u<3;++u) if(j+1==times[u]) forecast.point[m][u]=b.point();
                    if(j<lag) model.history[j+1]=b;
                    if(j>=lag) model.b[j-lag+1]=b;
                }
            }
            if(e.enemy && n==2) { HunchNN& hd=hunch_nn(); Vec mix{}; for(int m=0;m<MODES;++m) mix=mix+e.model[m].b[0].point()*e.model[m].w;
                hd.m0x=e.model[0].b[0].point().x; hd.m0y=e.model[0].b[0].point().y; hd.mixx=mix.x; hd.mixy=mix.y; hd.nnw=e.model[11].w; }
            e.dist=(e.model[0].b[0].point()-here).len();
            e.occupied=(target-here).sq()>500*500 ? sat((e.dist-(pos(p)-target).len()+350)/3500.) : 0;
            if(e.enemy) {
                enemies++;
                nearest=std::min(nearest,e.dist);
                double cost=e.dist+1000*(1-e.confidence)+(wall(here,e.model[0].b[0].point(),now)?1300:0);
                if(cost<minCost) { minCost=cost; focus=k; }
            }
        }
    }
    const Body& prediction(int k,int dt,int m=0) const {
        return dt<0 ? people[k].model[m].history[std::max(0,lag+dt)] : people[k].model[m].b[std::min(FUTURE,dt)];
    }
    // Own movement is current. A body push can locate a nearby opponent before vision catches up.
    void contactObservation() {
        if(now<=0) return;
        const Past& prev=history[(now-1)%HIST];
        const Action& a=prev.action;
        Body solo(prev.me);
        if(solo.st==S_RECALL && (a.mx || a.my || (a.act!=A_RECALL && a.act!=A_NONE))) {solo.st=S_FREE; solo.timer=0;}
        if(a.act) begin(solo,int(a.act),vec(a.ax,a.ay),prev.dart.st==D_HAND);
        Vec motion=vec(a.mx,a.my)*0.001;
        if(motion.sq()>1) motion=motion.unit();
        advance(solo,motion,now-1);
        Vec push=here-solo.point();
        double len=push.len();
        if(len>12 && len<c->body_r+36 && !circle_hits_wall(land(now-1).map,c->body_r+34,ir(here.x),ir(here.y))) {
            Vec other=here-push.unit(2*c->body_r);
            int owner=-1; double first=1e30,second=1e30;
            for(int k=0;k<n;++k) if(people[k].active) {
                double nearestModel=1e30;
                for(const Model& m:people[k].model) nearestModel=std::min(nearestModel,(m.b[0].point()-other).sq());
                if(nearestModel<first) {second=first;first=nearestModel;owner=k;}
                else second=std::min(second,nearestModel);
            }
            if(owner>=0 && first<3450*3450 && (second>2400*2400 || first<0.18*second)) {
                contactTime[owner]=now; contactPos[owner]=other;
            }
        }
        for(int k=0;k<n;++k) {
            Person& e=people[k];
            int age=now-contactTime[k];
            if(!e.active || age>=lag) continue;
            for(Model& m:e.model) {
                Body base=age?m.history[lag-age]:m.b[0];
                base.x=ir(contactPos[k].x); base.y=ir(contactPos[k].y);
                for(int j=-age;j<FUTURE;++j) {
                    Body& current=j<0?m.history[lag+j]:m.b[j];
                    const Body& next=j+1<0?m.history[lag+j+1]:m.b[j+1];
                    Vec intent=next.speed()*(1./c->run_v);
                    if(intent.sq()>1) intent=intent.unit();
                    current=base; predictStep(base,intent,now+j);
                }
                m.b[FUTURE]=base;
            }
            e.dist=(e.model[0].b[0].point()-here).len(); e.confidence=1;
            if(e.enemy && (focus<0 || e.dist<nearest+300)) { nearest=e.dist; focus=k; }
        }
    }
    // Trace closed swept segments, including the stationary part of a returning dart.
    Line fly(Dart& d,Vec owner,Vec oldOwner,int t) const {
        if(!dart_flying(d.st)) return {};
        i64 speed=dart_step_len(*c,d);
        i64 x=d.x,y=d.y,st=d.st; Vec a=pos(d);
        bool caught=false;
        if(st==D_OUT) {
            speed=imin(speed,d.left); d.left-=speed;
            x+=rdiv(d.vx*speed,1000); y+=rdiv(d.vy*speed,1000);
        } else if(speed) {
            i64 dx=ir(owner.x)-x,dy=ir(owner.y)-y;
            i64 len=(i64)std::sqrt(double(dx*dx+dy*dy));
            if(len<=speed) { x=ir(owner.x); y=ir(owner.y); caught=true; }
            else { x+=rdiv(dx*speed,len); y+=rdiv(dy*speed,len); }
        }
        i64 hx,hy;
        bool hitWall=(st!=D_CALL || !c->recall_wall) && seg_wall(land(t).map,d.x,d.y,x,y,hx,hy);
        if(hitWall) { x=hx; y=hy; }
        d.x=x; d.y=y; d.age++;
        Vec end=pos(d);
        if(hitWall) d.st=D_GROUND;
        else if(st==D_OUT && d.left<=0) { d.st=D_BACK; d.age=0; d.vx=d.vy=0; }
        else if(st!=D_OUT && (caught || segmentSq(a-oldOwner,end-owner)<=c->catch_r*c->catch_r)) d.st=D_HAND;
        return {a,end,true};
    }
    void knownDart(int k,int model,double weight) {
        Dart d=obs->d[k];
        const Player& p=obs->p[k];
        if(!dart_flying(d.st) && p.st!=S_THROW && p.st!=S_RECALL) return;
        Threat h; h.known=true; h.weight=weight; h.owner=k;
        h.returning=d.st==D_BACK || d.st==D_CALL || d.st==D_RISE;
        bool any=false;
        for(int j=-lag;j<HORIZON;++j) {
            Vec a,b;
            if(people[k].active) { a=prediction(k,j,model).point(); b=prediction(k,j+1,model).point(); }
            else a=b=pos(p);
            if(j+lag+1==p.timer && p.st==S_THROW && d.st==D_HAND) {
                d.st=D_OUT; d.left=c->range; d.age=0; d.x=ir(b.x); d.y=ir(b.y); d.vx=p.ax; d.vy=p.ay;
                continue;
            }
            if(j+lag+1==p.timer && p.st==S_RECALL && d.st==D_RISE) { d.st=D_CALL; d.age=0; }
            Line s=fly(d,b,a,now+j);
            if(s.on && d.st==D_HAND) people[k].ready=std::min(people[k].ready,j+1);
            if(j>=0 && s.on) { h.s[j]=s; any=true; }
            if(j<0 && s.on) {
                const auto& old=history[(now+j)%HIST];
                const auto& next=history[(now+j+1)%HIST];
                if(old.me.st==S_SLASH && old.me.timer==1 && c->block) {
                    Vec delta=s.a-pos(next.me);
                    if(delta.len()<=c->slash_reach && delta.dot(vec(old.me.ax,old.me.ay))>=c->block_cos*delta.len() && !wall(pos(next.me),s.a,now+j)) return;
                }
                if(dart_flying(old.dart.st) && next.dart.st==D_GROUND && (pos(next.dart)-s.b).len()<c->dart_v+2*c->dart_r) {
                    int pickup=int(std::ceil(std::max(0.,(b-pos(next.dart)).len()-c->pick_r-350)/c->run_v));
                    people[k].ready=std::min(people[k].ready,j+1+pickup);
                    return;
                }
            }
        }
        if(any) threats.push_back(h);
    }
    bool hiddenFrom(int k,int t) const {
        const Player& p=history[std::clamp(t,0,now)%HIST].me;
        if(p.expose || dart_flying(history[std::clamp(t,0,now)%HIST].dart.st)) return false;
        return cell_of_point(*c,gi->M(),p.x,p.y,t)==C_GRASS && (pos(p)-prediction(k,std::clamp(t-now,-lag,FUTURE)).point()).len()>c->see_r;
    }

    // ---- Engine rollouts (duel, near contact): replay the hidden lag with 5 opponent behaviours, then play each
    // shortlisted candidate 11 steps in the real engine against each behaviour (RLHF-style playOut).
    static constexpr int RSTEPS=24, RMODES=5;
    Action cmd(Vec m,int act=A_NONE,Vec aim=Vec{}) const {
        Action a; a.mx=ir(m.x*1000); a.my=ir(m.y*1000); a.act=act; a.ax=ir(aim.x*1000); a.ay=ir(aim.y*1000); return a;
    }
    Action enemyAct(const Game& g,int k,int mode,int t,const Player& seen,const Dart& seenD) const {
        const Player& p=g.p[k]; Vec here=pos(p), delta=pos(seen)-here; double dist=delta.len();
        Vec axis=delta.unit(), movement=vel(p).unit();
        bool has=g.d[k].st==D_HAND;
        double lead=mode==0?0:mode==1?c->delay+3.:mode==2?c->delay+dist/c->dart_v:mode==3?3.:9.;
        Vec aim=(delta+vel(seen)*lead).unit();
        if(mode==1 || mode==4) movement=g.d[k].st==D_GROUND?(pos(g.d[k])-here).unit():axis;
        if(mode==2 || mode==3) movement=(axis.left()*(mode==2?1.:-1.)+movement*0.55-axis*0.25).unit();
        if(pit(here+movement*double(c->run_v),t)) movement={};
        Action a=cmd(movement);
        bool locked=seen.st==S_STUN || seen.st==S_SLASHED || seen.st==S_KICKED;
        Vec q=delta+vel(seen)*(locked?2.:c->delay+1.);
        bool see=!wall(here,pos(seen),t);
        if((p.st==S_FREE || g.dash_moving(p)) && q.len()<c->slash_reach+100 && see) return cmd({},A_MELEE,q.unit());
        if(p.st!=S_FREE) return a;
        if(has && (mode==3 || mode==1) && (seen.st==S_THROW || seenD.st==D_OUT)) {
            Vec ray=seen.st==S_THROW?vec(seen.ax,seen.ay).unit():vec(seenD.vx,seenD.vy).unit();
            Vec src=seen.st==S_THROW?pos(seen):pos(seenD);
            double arrival=(here-src).dot(ray)-c->dart_v*(c->delay+(seen.st==S_THROW?-double(seen.timer):0.));
            if(arrival>300 && arrival<c->slash_reach+c->dart_v && std::abs((here-src).dot(ray.left()))<dartRadius) return cmd({},A_MELEE,ray*(-1));
        }
        bool chase=!has;
        if(chase && (mode==1 || mode==4) && !p.cd && q.len()>1900 && q.len()<4700 && !pit(here+q.unit()*double(c->dash_v*c->dash_t),t+6))
            return cmd({},A_DASH,q.unit());
        if(has && dist<(locked?6200:mode==1?3000:mode==3?3800:mode==4?4350:5200) && see) return cmd(movement,A_THROW,aim);
        return a;
    }
    Action othersAct(const Game& g,int k,int m,int t,const Player& us,const Dart& usD) const {
        if(enemies<=1) return enemyAct(g,k,m,t,us,usD);
        Vec base=pos(g.p[k]); double best=(pos(us)-base).len(); int who=-1;
        for(int q=0;q<n;++q) if(q!=k && q!=seat && g.p[q].alive && !g.p[q].unknown && gi->team[q]!=gi->team[k]) {
            double d=(pos(g.p[q])-base).len(); if(d<best) { best=d; who=q; }
        }
        return who<0?enemyAct(g,k,m,t,us,usD):enemyAct(g,k,m,t,g.p[who],g.d[who]);
    }
    double armedness(const Game& g,int k) const {
        const Dart& d=g.d[k];
        if(d.st==D_HAND) return 1;
        if(d.st==D_BACK || d.st==D_CALL) return 0.6;
        if(d.st==D_GROUND || d.st==D_RISE) return 0.5*sat(1-(pos(d)-pos(g.p[k])).len()/6000.);
        return 0;
    }
    double balance(const Game& g,int me,int en) const { return armedness(g,me)-armedness(g,en); }
    mutable array<double,RMODES> rskill{}; mutable array<Vec,RMODES> rpred{}; mutable int rpredT=-10;
    bool rollStarts(array<Game,RMODES>& st,array<double,RMODES>& w) const {
        int k=focus; if(k<0 || !obs->p[k].vis) return false;
        const int D=int(c->delay);
        if(rpredT==now-1) for(int m=0;m<RMODES;++m) {   // online skill: did mode m predict the opponent's newly observed position?
            double e=(rpred[m]-pos(obs->p[k])).len();
            rskill[m]=0.94*rskill[m]+0.06*std::exp(-e*e/(2*250.*250.));
        }
        for(int m=0;m<RMODES;++m) {
            Game g(*gi,*obs); g.t=now-lag; bool consistent=true;
            for(int h=-lag;h<0;++h) {
                const Past& P=history[(now+h+HIST)%HIST];
                g.p[seat]=P.me; g.p[seat].team=gi->team[seat]; g.d[seat]=P.dart;
                Action a[MAXP]{}; a[seat]=P.action;
                const Past& S=history[std::max(0,now+h-D)%HIST];
                for(int q=0;q<n;++q) if(q!=seat && g.p[q].alive && !g.p[q].unknown) a[q]=othersAct(g,q,m,now+h,S.me,S.dart);
                g.over=false; g.step(a);
                if(h==-lag) rpred[m]=pos(g.p[k]);
                const Player& real=history[(now+h+1)%HIST].me;
                if(!g.p[seat].alive || (g.p[seat].st==S_STUN)!=(real.st==S_STUN)) consistent=false;
            }
            g.p[seat]=obs->me(); g.p[seat].team=gi->team[seat]; g.d[seat]=obs->my_dart();
            for(int q=0;q<n;++q) if(q!=seat && obs->p[q].alive) g.p[q].alive=1;
            g.over=false;
            st[m]=g; w[m]=(consistent?1.:0.13)*std::exp(ROLL_S*rskill[m]);
        }
        rpredT=now;
        return true;
    }
    double rollValue(const Route& r,const array<Game,RMODES>& st,const array<double,RMODES>& w) const {
        const int k=focus, D=int(c->delay);
        double total=0,wsum=0;
        for(int m=0;m<RMODES;++m) {
            Game g=st[m];
            array<Player,RSTEPS> fut{}, foe{}; array<Dart,RSTEPS> wep{};
            double res=0, b0=balance(g,seat,k);
            for(int h=0;h<int(ROLL_H) && g.p[seat].alive;++h) {
                fut[h]=g.p[seat]; foe[h]=g.p[k]; wep[h]=g.d[seat];
                const Past& S=history[std::max(0,now+h-D)%HIST];
                const Player& seen=h>=D?fut[h-D]:S.me; const Dart& seenD=h>=D?wep[h-D]:S.dart;
                Action a[MAXP]{};
                if(h==0) a[seat]=cmd(r.action==A_RECALL?Vec{}:r.move,r.action,r.aim);
                else {
                    Vec mv=(r.turn>=0 && h>=r.turn)?r.after:r.move;
                    a[seat]=cmd(r.action==A_RECALL?Vec{}:mv);
                    if(g.p[seat].st==S_FREE || g.dash_moving(g.p[seat])) {
                        Vec target=h>=D?pos(foe[h-D])+vel(foe[h-D])*(c->delay+1.):pos(g.p[k]);
                        Vec delta=target-pos(g.p[seat]);
                        if(r.follow>=0 && h==r.follow) a[seat]=cmd({},A_MELEE,delta.unit());
                        else if(delta.len()<c->slash_reach-100 && !(h<int(ROLL_NA) && r.action!=A_MELEE && r.follow<0) && !wall(pos(g.p[seat]),target,now+h)) a[seat]=cmd({},A_MELEE,delta.unit());
                        else if(ROLL_T>0 && g.p[seat].st==S_FREE && g.d[seat].st==D_HAND && h>2 && delta.len()<ROLL_T && !wall(pos(g.p[seat]),target,now+h)) a[seat]=cmd(mv,A_THROW,delta.unit());
                    }
                }
                for(int q=0;q<n;++q) if(q!=seat && g.p[q].alive && !g.p[q].unknown) a[q]=othersAct(g,q,m,now+h,seen,seenD);
                bool wasStun=g.p[seat].st==S_STUN; i64 kills=g.p[seat].kills;
                g.over=false; g.step(a);
                double decay=1.-0.035*h;
                res+=(g.p[seat].kills-kills)*decay*(enemies<=1?90.:81.);
                if(!g.p[seat].alive) { res-=(enemies<=1?102.:135.)*decay; break; }
                if(!wasStun && g.p[seat].st==S_STUN) res-=26*decay;
                if(ROLL_P>0) for(int q: {seat,k}) if(g.p[q].alive && g.p[q].st==S_STUN && g.p[q].timer==c->kick_stun) {
                    Game f=g; Action none[MAXP]{};   // follow the kick slide to see whether it ends in a pit
                    for(int u=0;u<int(c->kick_stun)+1 && f.p[q].alive && !f.over;++u) { f.over=false; f.step(none); }
                    if(!f.p[q].alive) res+=(q==seat?-100.:85.)*decay*ROLL_P;
                }
                if(enemies<=1 && !g.p[k].alive) { if(ROLL_WIN>0 && g.p[seat].kills==kills) res+=90.*decay*ROLL_WIN; break; }
            }
            if(g.p[seat].alive && g.p[k].alive) res+=48*(balance(g,seat,k)-b0);
            total+=w[m]*res; wsum+=w[m];
        }
        return wsum>0?total/wsum:0;
    }
    double dshEff(int k) const {
        if(DSHP==0) return DSH;
        const Learning& L=learned[k];
        double rc=(L.tc+PCN*PC0)/(L.oc+PCN), rf=(L.tf+PFN*PF0)/(L.of+PFN);
        return std::pow(std::clamp(rc/rf,0.5,12.),DSHP);
    }
    void throwResponse() {   // online: does this opponent throw more when its delayed view shows us committed?
        if(!duo) return;
        for(int k=0;k<n;++k) if(k!=seat) {
            const Player& p=obs->p[k]; Learning& L=learned[k];
            bool start=p.vis && p.st==S_THROW && L.pst>=0 && L.pst!=S_THROW;
            if(L.pready) { if(L.pseen) { L.oc+=1; L.tc+=start; } else { L.of+=1; L.tf+=start; } }
            int r=now-lag;
            const Player& meThen=history[std::max(r,0)%HIST].me;
            double d=(pos(p)-pos(meThen)).len();
            L.pready=p.vis && p.st==S_FREE && obs->d[k].st==D_HAND && d>2500 && d<4500;
            L.pseen=committedSt(history[std::max(r-int(c->delay),0)%HIST].me.st);
            L.pst=p.vis?p.st:-1;
            if(DSHDBG>0 && now==int(DSHDBG)) std::fprintf(stderr,"DSH %g %g %g %g\n",L.oc,L.tc,L.of,L.tf);
        }
    }
    void imagined(int k) {
        const Person& e=people[k];
        if(e.ready>=HORIZON-3 || !e.enemy || e.dist>c->range+3800) return;
        int start=std::max(e.ready,-lag);
        if(e.observed.st!=S_FREE) start=std::max(start,int(e.observed.timer)-lag);
        if(start>=HORIZON-3) return;
        double interest=1;
        for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
            double dist=(prediction(q,0).point()-prediction(k,0).point()).len();
            if(dist<e.dist-700) interest=std::min(interest,0.48);
        }
        const int shots[4]={start,start+2,start+5,start+9};
        const array<double,6> prior={0.19,0.12,0.14,0.15,0.12,0.28};
        array<double,6> weights{};
        double total=0;
        for(int a=0;a<6;++a) {
            weights[a]=prior[a]*std::exp(5.5*learned[k].aimSkill[a]); total+=weights[a];
        }
        for(int u=0;u<4;++u) for(int m=0;m<(obs->p[k].vis?1:n>4?2:4);++m) {
            double place=obs->p[k].vis?1:fog[k].weight[m];
            if(place<0.055) continue;
            int at=shots[u], seen=std::clamp(now+at-int(c->delay),0,now);
            if(at+c->throw_pre>=HORIZON) continue;
            Vec origin=prediction(k,at,m).point();
            Vec self=selfAt(seen);
            double distance=(self-origin).len();
            if(distance>c->range+2400) continue;
            bool hidden=hiddenFrom(k,seen);
            array<Vec,6> dirs{}; array<double,6> mass{}; int count=0;
            for(int a=0;a<6;++a) {
                Vec target=a==5 && n<=4 && (m==0 || place>0.25)?modeledAim(origin,seen,distance/(0.81*c->dart_v)):
                    priorAim(std::min(a,4),seen,distance/(0.81*c->dart_v));
                Vec dir=(target-origin).unit();
                int i=0; while(i<count && dirs[i].dot(dir)<0.9987) ++i;
                if(i==count) dirs[count++]=dir;
                mass[i]+=weights[a]/total;
            }
            for(int a=0;a<count;++a) {
                Vec dir=dirs[a]*1000;
                Vec release=origin+prediction(k,at,m).speed()*(0.40*c->throw_pre);
                Dart d; d.st=D_OUT; d.x=ir(release.x); d.y=ir(release.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
                Threat h; h.owner=k;
                h.signal=at+int(c->delay)+1;
                h.weight=interest*place*(hidden?0.14:1.0)*(u==0?0.34:u==1?0.26:u==2?0.23:0.17)*mass[a];
                if((duo && (DSH!=1. || FRE!=1. || DSHP!=0.)) || (!duo && FFA_DSH!=1.)) {   // the shooter's decision depends on what it sees us doing (delayed view)
                    int raw=now+at-int(c->delay);
                    if(raw<=now) h.weight*=committedSt(history[std::max(raw,0)%HIST].me.st)?(duo?dshEff(k):FFA_DSH):(duo?FRE:1.);
                    else h.view=raw-now;   // future view: depends on the candidate route, applied in evaluate()
                }
                bool any=false;
                for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
                    Line line=fly(d,origin,origin,now+j);
                    double possible=c->run_v*(j+1)+c->dash_t*(c->dash_v-c->run_v)+dartRadius+600;
                    if(j>=0 && segmentSq(line.a-here,line.b-here)<possible*possible) { h.s[j]=line; any=true; }
                }
                if(any) threats.push_back(h);
            }
        }
    }

    void crossfire(int k) {
        const Person& shooter=people[k];
        if(n!=4 || !shooter.active || shooter.ready>=6 || shooter.occupied<0.15) return;
        int first=std::max(-lag,shooter.ready);
        if(shooter.observed.st!=S_FREE) first=std::max(first,int(shooter.observed.timer)-lag);
        for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
            for(int at: {first,first+3,first+6}) {
                if(at+c->throw_pre>=HORIZON) continue;
                Vec origin=prediction(k,at).point(),target=prediction(q,at+3).point();
                Vec v=target-origin;
                if(v.len()>c->range+1300 || (here-origin).dot(v)<0 || std::abs((here-origin).dot(v.unit().left()))>3400) continue;
                Vec dir=v.unit(1000);
                Dart d; d.st=D_OUT; d.x=ir(origin.x); d.y=ir(origin.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
                Threat h; h.owner=k; h.signal=at+int(c->delay)+1; h.weight=0.18*shooter.occupied;
                bool any=false;
                for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
                    Line s=fly(d,origin,origin,now+j);
                    if(j>=0) { h.s[j]=s; any=true; }
                }
                if(any) threats.push_back(h);
            }
        }
    }

    void prepareRush(int k) {
        const Person& e=people[k];
        if(!e.active || !e.enemy || e.dist>7600) return;
        const Player& p=e.observed;
        int pre=int(c->dash_pre), travel=int(c->dash_t);
        int total=int(c->dash_pre+c->dash_t+c->dash_post);
        bool known=p.st==S_DASH;
        for(int seed=0;seed<(known?1:3);++seed) {
            int at=known? -lag-(total-int(p.timer)) : -lag+int(p.cd)+seed*4;
            if(!known && p.st!=S_FREE) at=std::max(at,int(p.timer)-lag);
            if(at+pre+3>=HORIZON) continue;
            int seen=std::clamp(now+at-int(c->delay),0,now);
            Vec origin=known?pos(p):prediction(k,at).point();
            if(known) {
                int moved=std::clamp(total-int(p.timer)-pre,0,travel);
                origin=origin-vec(p.ax,p.ay)*(double(moved)*c->dash_v/1000);
            }
            if(!known && (origin-selfAt(seen)).len()>5700) continue;
            for(int m=0;m<(known?1:2);++m) {
                Vec d=known?vec(p.ax,p.ay).unit():(selfAt(seen)+vel(history[seen%HIST].me)*(m?5.:0.)-origin).unit();
                for(int move=1;move<travel;++move) {
                    int hit=at+pre+move+int(c->slash_pre)-1;
                    if(hit<0 || hit>=HORIZON) continue;
                    Vec point=origin+d*((move+1)*c->dash_v);
                    if(pit(point,now+hit) || wall(origin,point,now+hit)) continue;
                    int sight=std::clamp(now+hit-int(c->slash_pre)-int(c->delay)+1,0,now);
                    Vec aim=(selfAt(sight)-point).unit();
                    double w=known?1.0:(m?0.38:0.62)*(seed?0.32:0.36);
                    if(!known && hiddenFrom(k,seen)) w*=0.28;
                    rushes.push_back({point,aim,d,w,k,hit});
                }
            }
        }
    }

    array<double,FUTURE+1> flight{};
    struct Shot { Vec dir; double quality=0; int target=-1; };
    void prepareEvasion(int k) {
        Person& e=people[k];
        int react=std::min(FUTURE-1,int(c->delay)+1);
        for(int m=0;m<MODES;++m) {
            Vec side=(e.model[m].b[react].point()-here).unit().left();
            for(int option=0;option<4;++option) {
                Body b=e.model[m].b[react];
                if(b.st==S_RECALL) { b.st=S_FREE; b.timer=0; }
                Evasion& ev=e.evade[m][option];
                Vec move=option%2?side:side*(-1);
                ev.point[react]=b.point();
                bool canDash=option>=2 && e.observed.cd<=lag+react;
                for(int j=react;j<FUTURE;++j) {
                    if(canDash && b.st==S_FREE) {
                        begin(b,A_DASH,move,e.hand); canDash=false;
                    }
                    predictStep(b,move,now+j);
                    ev.point[j+1]=b.point();
                }
            }
        }
    }
    double testAim(int k,Vec origin,Vec aim,double cutoff) const {
        const Person& e=people[k];
        double sum=0;
        int begin=int(c->throw_pre);
        const int react=int(c->delay)+1;
        for(int m=0;m<MODES;++m) {
            const Model& model=e.model[m];
            double natural=0,early=0,parry=0;
            array<double,4> evasive{};
            auto contact=[&](Vec a,Vec b) {
                double d2=segmentSq(a,b);
                if(d2>(dartRadius+180)*(dartRadius+180)) return 0.;
                return sat((dartRadius+180-std::sqrt(d2))/340);
            };
            for(int j=begin;j<FUTURE;++j) {
                double a=flight[j],b=std::min(cutoff,flight[j+1]);
                if(a>cutoff || b<a || a>=c->range) break;
                Vec from=origin+aim*a, to=origin+aim*b;
                const Body& p=model.b[j];
                double cover=contact(from-p.point(),to-model.b[j+1].point());
                natural=std::max(natural,cover);
                if(j<react) early=std::max(early,cover);
                else {
                    for(int u=0;u<4;++u) {
                        const auto& ep=e.evade[m][u].point;
                        evasive[u]=std::max(evasive[u],contact(from-ep[j],to-ep[j+1]));
                    }
                    int canStart=j+1-int(c->slash_pre);
                    if(c->block && canStart>=react && e.ready<=canStart && model.b[canStart].st==S_FREE) {
                        Vec base=model.b[canStart].point();
                        double sep=(from-base).len();
                        if(sep<=c->slash_reach+200) {
                            double chance=sat((c->slash_reach+200-sep)/420);
                            parry=std::max(parry,chance);
                        }
                    }
                }
            }
            double average=0,least=1;
            for(double q:evasive) { average+=q*0.25; least=std::min(q,least); }
            double distracted=e.occupied*0.19;
            double late=((0.44+distracted)*natural+(0.29-0.4*distracted)*average+(0.27-0.6*distracted)*least)
                *(1-(0.58-0.18*e.occupied)*parry);
            sum+=model.w*(e.enemy?std::max(early,late):std::max(natural,average));
        }
        return sum;
    }
    double throwNeed(int targetId) const {
        double need=duo?0.29+THR_D:(enemies>1?0.235:0.27)+THR_F;
        if(targetId<0) return need;
        const Person& target=people[targetId];
        if(target.ready>4) need-=duo?0.083-DENY_T-DENY_A*learned[targetId].thrownUn/(learned[targetId].thrownUn+2.)-DENY_M*learned[targetId].thrownAt/(learned[targetId].thrownAt+2.):0.065-FFA_T;
        else {
            need+=0.20*sat((target.dist-3700)/2200);
            if(duo && target.hand) need+=0.19*sat((target.dist-2300)/2000);
        }
        if(target.hand && learned[targetId].parries) need+=0.13*sat((target.dist-3400)/1750.);
        if(target.hand) need+=PW*(learned[targetId].parries+0.3)/(learned[targetId].thrownAt+3.);
        need-=0.075*target.occupied;
        const auto& p=target.observed;
        if(p.st!=S_STUN) need+=0.12*sat((now-c->col_start)/90.);
        if(targetId==focus && p.st!=S_STUN) need+=0.15*pressure*sat((target.dist-2100)/1900);
        if(SELECTIVITY>0 && duo && obs->p[targetId].vis) {
            double range=sat((target.dist-1900)/1350.);
            // Charge a mobile, armed defender more for a contested attack.
            if(target.hand && p.st==S_FREE) {
                double closing=vel(p).dot((here-pos(p)).unit())/c->run_v;
                need+=SELECTIVITY*range*(1.-0.65*sat(closing));
            }
            // A recently seen dash constrains the landing point even near its end.
            if(p.st==S_DASH && p.timer>=lag) need-=SELECTIVITY*0.9;
        }
        return need;
    }
    Shot aimShot(Vec origin) const {
        Shot result;
        double bestUtility=-1e30;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || !e.enemy || e.dist>c->range+3500 || e.confidence<0.17) continue;
            array<Vec,30> dirs{};
            int count=0;
            auto add=[&](Vec v) {
                v=v.unit();
                if(v.sq()<0.5) return;
                for(int i=0;i<count;++i) if(dirs[i].dot(v)>0.99985) return;
                if(count<(int)dirs.size()) dirs[count++]=v;
            };
            Vec average{};
            for(int m=0;m<MODES;++m) {
                const Model& model=e.model[m];
                double error=1e30; Vec best;
                for(int j=int(c->throw_pre)+1;j<=FUTURE && flight[j-1]<c->range;++j) {
                    Vec delta=model.b[j].point()-origin;
                    double dd=std::abs(flight[j]-delta.len());
                    if(dd<error) { error=dd; best=delta; }
                }
                add(best); average=average+best.unit()*model.w;
            }
            add(average);
            add(e.model[0].b[0].point()-origin);
            add(average+average.left()*0.085); add(average-average.left()*0.085);
            for(int m: {0,1,8}) for(int u=0;u<2;++u) {
                Vec at{}; double err=1e30;
                for(int j=int(c->delay)+2;j<=FUTURE && flight[j-1]<c->range;++j) {
                    Vec d=e.evade[m][u].point[j]-origin;
                    double delta=std::abs(d.len()-flight[j]);
                    if(delta<err) {err=delta; at=d;}
                }
                add(at);
            }
            for(int i=0;i<count;++i) {
                Vec aim=dirs[i],end=origin+aim*double(c->range);
                i64 hx,hy;
                double cutoff=c->range;
                if(seg_wall(land(now).map,ir(origin.x),ir(origin.y),ir(end.x),ir(end.y),hx,hy))
                    cutoff=std::min(cutoff,(vec(hx,hy)-origin).len());
                if(cutoff<100) continue;
                double v=testAim(k,origin,aim,cutoff)*e.confidence;
                for(int q=0;q<n;++q) {
                    if(q==k || !people[q].active || people[q].dist>c->range+2200) continue;
                    Vec rel=prediction(q,0).point()-origin;
                    double along=rel.dot(aim);
                    if(along < -600 || along>cutoff+2000 || std::abs(rel.dot(aim.left()))>3400) continue;
                    v+=testAim(q,origin,aim,cutoff)*(people[q].enemy?0.30:-1.8)*people[q].confidence;
                }
                // A distant wall impact strands the dart outside immediate pickup range.
                if(cutoff<c->range-10 && cutoff>c->pick_r+200) v-=0.042;
                if(FFA_TARGET && n==4) {
                    double utility=v-1.28*throwNeed(k);
                    if(v>0 && utility>bestUtility) { result={aim,v,k}; bestUtility=utility; }
                } else if(v>result.quality) result={aim,v,k};
            }
        }
        return result;
    }
    double positionValue(Vec q,int dt,bool picked=false,bool thrown=false) const {
        const Terrain& z=land(now+dt);
        double room=z.sample(z.room,q)/1000;
        double center=z.sample(z.core,q)/1000;
        double late=sat((now-c->col_start+75)/110.);
        double v=-(0.72+0.92*late)*center + 0.9*std::min(1.7,room);
        if(n==4) v-=1.4*late*center + 1.3*late*std::max(0.,1.25-room);
        if(duo) v-=2.0*late*center + 1.3*late*std::max(0.,1.25-room);
        v+=(1.0+2.4*flank)*terrain[strategyPhase].sample(strategy,q);
        if(room<0.38) v-=1.65*(0.38-room);
        int cell=cell_of_point(*c,gi->M(),ir(q.x),ir(q.y),now+dt);
        int wave=gi->M().wave(cell_index(ir(q.x)),cell_index(ir(q.y)));
        i64 fall=wave_fall_step(*c,wave);
        if(fall>=0) v-=17*sat(1-(fall-now-dt)/36.);
        bool armed=(obs->my_dart().st==D_HAND && !thrown) || picked;
        double near=100,second=100, distFocus=0;
        for(int k=0;k<n;++k) {
            if(!people[k].active) continue;
            Vec en=prediction(k,dt).point();
            double dist=(q-en).len()/1000.;
            if(!people[k].enemy) { v-=1.5*std::max(0.,1.8-dist); continue; }
            if(dist<near) { second=near; near=dist; } else second=std::min(second,dist);
            if(k==focus) distFocus=dist;
            if(people[k].ready<=dt+1) v-=(armed?(duo?KEEP_W:1.55):2.65)*std::max(0.,(armed?(duo?KEEP_R:2.55):4.65)-dist);
            if(duo && armed && k==focus && (EVADE_W>0 || SPACE_W>0) && people[k].ready<=dt+1 && dist<7.5 && !wall(q,en,now+dt)) {
                // Codex option 1: be away from where the enemy (seeing us lag steps late) would aim, and keep spacing.
                const Player& seen=history[(now-lag+HIST)%HIST].me;
                Vec sp=pos(seen), lin=sp+vel(seen)*double(lag+dt);
                double dev=std::min((q-sp).len(),(q-lin).len())/1000.;
                v+=EVADE_W*sat(dev/1.2)*sat((7.5-dist)/3.)-SPACE_W*std::max(0.,SPACE_R-dist);
            }
            if(duo && armed && k==focus && (obs->d[k].st==D_GROUND || (DENY_G!=1. && (obs->d[k].st==D_RISE || obs->d[k].st==D_CALL))) && dist<8.0) {
                Vec item=pos(obs->d[k]);
                double enemyWalk=(en-item).len()/1000.;
                double myWalk=(q-item).len()/1000.;
                double open=!wall(q,item,now+dt) && !wall(q,en,now+dt)?1.:0.35;
                double guard=sat((enemyWalk-1.2)/2.6)*sat((7.-enemyWalk)/2.);
                v+=2.3*DENY_G*open*guard*sat((enemyWalk+0.6-myWalk)/2.2)-DENY_P*std::max(0.,myWalk-1.5);
            }
            if(people[k].ready>dt-1 && dist<5.15) {
                Vec dir=q-en;
                double danger=pitBehind(q,dir,now+dt);
                double nearKick=sat((5.15-dist)/2.9);
                double cost=duo?PITK*(3.8+14.0*late):2.4+5.8*late;
                v-=cost*danger*nearKick;
                if(!armed && dist<4.6) v+=(duo?3.7+5.0*late:1.7+2.3*late)*pitBehind(en,dir*(-1),now+dt)*nearKick;
            }
        }
        if(focus>=0) {
            double range=people[focus].ready<dt+3?(duo?RANGE_A:4.0):2.6-1.2*pressure;
            double pull=1.;
            if(HOLD_R!=1. && duo && armed) {
                // we stand on ground that outlives the opponent's: let the collapse move them, keep the dart
                auto left=[&](Vec u){ int w=gi->M().wave(cell_index(ir(u.x)),cell_index(ir(u.y))); i64 f=wave_fall_step(*c,w); return f<0?999.:double(f-now-dt); };
                double mine=left(q), theirs=left(prediction(focus,dt).point());
                if(theirs<HOLD_T && mine>theirs+HOLD_M) pull=HOLD_R;
            }
            if(armed) v-=pull*(enemies>1?0.67+0.95*pressure:1.38+2.35*pressure)*std::max(0.,distFocus-range);
            if(!armed && obs->my_dart().st!=D_GROUND && obs->my_dart().st!=D_RISE)
                v-=0.38*std::max(0.,distFocus-6.0);
        }
        if(enemies>1) {
            v-=2.8*std::max(0.,5.8-second);
            if(!armed) v-=1.7*std::max(0.,4.1-near);
        }
        if(cell==C_GRASS && near>c->see_r/1000.) {
            v+=armed?1.7:0.55;
            if(obs->me().expose<=dt && armed) v+=0.8;
        }
        const Dart& d=obs->my_dart();
        if(!picked && (d.st==D_GROUND || d.st==D_RISE)) {
            double dist=(pos(d)-q).len()/1000.;
            v-=(duo || !REC_DO?REC_W:1.)*recovery*1.42*std::min(6.0,std::max(0.,dist-c->pick_r/1000.));
        }
        return v;
    }

    struct Path {
        array<Vec,HORIZON+1> p{};
        array<int,HORIZON+1> st{};
        double terrainCost=0;
        int pickup=99;
    };
    Path routePath(const Route& r) const {
        Path path;
        Body b(obs->me());
        bool hand=obs->my_dart().st==D_HAND;
        if(b.st==S_RECALL && r.action!=A_RECALL && (r.move.sq()>0 || r.action)) { b.st=S_FREE; b.timer=0; }
        begin(b,r.action,r.aim,hand);
        Vec move=r.move;
        path.p[0]=here; path.st[0]=b.st;
        for(int j=0;j<HORIZON;++j) {
            if(r.turn==j) move=r.after;
            if(r.follow==j) begin(b,A_MELEE,{1,0},hand);
            Body old=b;
            if(!advance(b,move,now+j)) {
                bool locked=(old.st!=S_FREE && old.st!=S_THROW && old.st!=S_THROWN);
                if(j==0 || locked) path.terrainCost=std::max(path.terrainCost,280.0-4*j);
                else path.terrainCost=std::max(path.terrainCost, std::max(0.,(6.0-j)*0.73));
                b=old; move={};
                if(!advance(b,move,now+j)) { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
            }
            path.p[j+1]=b.point(); path.st[j+1]=b.st;
            if(obs->my_dart().st==D_GROUND && path.pickup>j && (b.point()-pos(obs->my_dart())).sq()<=c->pick_r*c->pick_r)
                path.pickup=j;
        }
        return path;
    }
    double meleeValue(const Path& p,Vec aim,int hit,bool armed) const {
        if(hit<1 || hit>HORIZON) return 0;
        Vec self=p.p[hit];
        double result=0;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || e.dist>7500) continue;
            double score=0;
            for(int m=0;m<MODES;++m) {
                const Body& b=e.model[m].b[hit];
                Vec delta=b.point()-self;
                double d=delta.len();
                double reach=armed?c->slash_reach:c->kick_reach;
                if(d>reach+270 || (!armed && kickProtected(e.model[m].b[hit-1]))) continue;
                if(d>c->body_r && delta.dot(aim)<d*(armed?c->slash_cos:c->kick_cos)/1000.) continue;
                if(wall(self,b.point(),now+hit-1)) continue;
                double late=sat((now-c->col_start+10)/90.);
                double strength=armed?32.0+13.0*pressure:12.2+5.0*late;
                if(!armed) {
                    strength+=(duo?29+15*late:15+6*late)*pitBehind(b.point(),delta,now+hit);
                    if(b.st==S_DASH || b.st==S_RECALL || b.st==S_SLASHED || b.st==S_KICKED) strength+=2.2;
                }
                score+=strength*sat((reach+220-d)/440)*e.model[m].w;
            }
            result+=score*(e.enemy?e.confidence:-1.8);
        }
        return result;
    }
    Vec meleeAim(const Path& p,int hit) const {
        if(focus<0) return {1,0};
        Vec sum{}; double best=-1;
        for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
            Vec v{}; double w=0;
            for(const Model& m:people[k].model) {
                Vec d=m.b[hit].point()-p.p[hit];
                double factor=m.w*sat((c->slash_reach+750-d.len())/800);
                v=v+d.unit()*factor; w+=factor;
            }
            w*=people[k].confidence;
            if(w>best) { best=w; sum=v; }
        }
        Vec aim=sum.unit();
        return aim.sq()>0.5?aim:(prediction(focus,0).point()-here).unit();
    }
    double evaluate(Route r,const Shot& shot) const {
        Path path=routePath(r);
        double value=-path.terrainCost;
        const bool fix=TFIX==2 || (TFIX==1 && duo);
        auto th=[&](int dt){ return fix && r.action==A_THROW && obs->my_dart().st==D_HAND && dt>=int(c->throw_pre); };
        value+=0.20*positionValue(path.p[3],3,path.pickup<3,th(3))+0.40*positionValue(path.p[7],7,path.pickup<7,th(7))
            +0.40*positionValue(path.p[HORIZON],HORIZON,path.pickup<HORIZON,th(HORIZON));
        bool armed=obs->my_dart().st==D_HAND;
        if(path.pickup<99 && r.action!=A_RECALL) value+=4.3-0.19*path.pickup;
        bool strike=r.action==A_MELEE || r.follow>=0;
        bool slash=strike && armed;
        int hit=(armed?int(c->slash_pre):int(c->kick_pre))+std::max(0,r.follow);
        Vec strikeAim=r.follow>=0?meleeAim(path,hit):r.aim;
        if(r.parry>=0) strikeAim=(threats[r.parry].s[hit-1].a-path.p[hit]).unit();
        double melee=0;
        if(strike) {
            melee=meleeValue(path,strikeAim,hit,armed);
            double discount=1/(1+0.085*std::max(0,r.follow));
            value+=discount*melee-(armed?4.1:3.7);
            if(slash && duo && (SLK>0 || SLL>0) && focus>=0 && hit<=HORIZON) {
                // a missed slash locks us next to an unarmed kicker: costly when a pit is behind us
                Vec me=path.p[hit], en=prediction(focus,hit).point();
                double late=sat((now-c->col_start+75)/110.);
                if((me-en).len()<2600 && pitBehind(me,me-en,now+hit)) value-=SLK*(0.35+late);
                if(SLL>0 && people[focus].ready>2 && (me-en).len()<2600) value-=SLL*late;
            }
        }
        if(r.action==A_THROW) {
            double need=throwNeed(shot.target);
            value+=24*(shot.quality-(duo?1.32:1.28)*need);
        }
        if(r.action==A_DASH) {
            value-=1.85-1.1*pressure+(duo?DASH_D:0.);
            if(focus>=0 && people[focus].ready<7 && nearest<7900 && !hiddenFrom(focus,now)) value-=4.8;
        }
        if(r.action==A_RECALL) {
            double dist=(pos(obs->my_dart())-here).len()/1000.;
            value+=std::min(6.4,1.2+0.85*dist)+1.6*(1-recovery)+(duo || !REC_DO?RECALL_B:0.);
            if(obs->me().st==S_RECALL) value+=(c->recall_pre-obs->me().timer)*0.55;
            if(focus>=0 && people[focus].hand && nearest<6500 && !wall(here,prediction(focus,0).point(),now))
                value-=1.5;
        }
        array<Line,HORIZON> own{};
        {
            Dart d=obs->my_dart();
            int start=0;
            if(r.action==A_THROW || obs->me().st==S_THROW) {
                start=int(r.action==A_THROW?c->throw_pre:obs->me().timer);
                d.x=ir(path.p[start].x); d.y=ir(path.p[start].y);
                d.st=D_OUT; d.left=c->range; d.age=0;
                Vec aim=r.action==A_THROW?r.aim:vec(obs->me().ax,obs->me().ay)*0.001;
                d.vx=ir(aim.x*1000); d.vy=ir(aim.y*1000);
            } else if(r.action==A_RECALL) {
                start=int((obs->me().st==S_RECALL?obs->me().timer:c->recall_pre)-1);
                d.st=D_CALL; d.age=0;
            }
            array<double,MAXP> returnHit{};
            for(int j=start;j<HORIZON && dart_flying(d.st);++j) {
                bool back=d.st==D_BACK || d.st==D_CALL;
                own[j]=fly(d,path.p[j+1],path.p[j],now+j);
                if(back) {
                    for(int k=0;k<n;++k) if(people[k].active) {
                        double hitProb=0;
                        for(int m: {0,1,2,3,4}) {
                            const Model& model=people[k].model[m];
                            double d2=segmentSq(own[j].a-model.b[j].point(),own[j].b-model.b[j+1].point());
                            if(d2<(dartRadius+320)*(dartRadius+320))
                                hitProb+=model.w*sat((dartRadius+320-std::sqrt(d2))/460);
                        }
                        returnHit[k]=std::max(returnHit[k],hitProb/(1+0.04*j));
                    }
                    if(d.st==D_HAND) value+=(duo?1.4:CATCH_F)*(1-j/double(HORIZON));
                }
            }
            for(int k=0;k<n;++k) value+=returnHit[k]*(people[k].enemy?12.0:-24.0);
        }
        array<array<double,HORIZON+1>,MAXP> defeated{};
        array<double,MAXP> interrupted{};
        if(strike || dart_flying(obs->my_dart().st) || r.action==A_THROW || r.action==A_RECALL) {
            for(int k=0;k<n;++k) {
                const Person& e=people[k];
                if(!e.active || !e.enemy || e.dist>c->range+2100) continue;
                for(const Model& m:e.model) {
                    double prev=0;
                    for(int j=0;j<HORIZON;++j) {
                        double chance=0;
                        if(own[j].on) {
                            double d2=segmentSq(own[j].a-m.b[j].point(),own[j].b-m.b[j+1].point());
                            if(d2<(dartRadius+110)*(dartRadius+110)) {
                                double react=(j<=c->delay || m.b[j].st==S_STUN)?0.92:0.55;
                                chance=react*sat((dartRadius+110-std::sqrt(d2))/270);
                            }
                        }
                        if(slash && j+1==hit) {
                            Vec d=m.b[hit].point()-path.p[hit];
                            double len=d.len();
                            if(len<c->slash_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->slash_cos/1000.) &&
                                !wall(path.p[hit],m.b[hit].point(),now+j))
                                chance=std::max(chance,0.98*sat((c->slash_reach+170-len)/320));
                        }
                        if(strike && !armed && j+1==hit && !kickProtected(m.b[j])) {
                            Vec d=m.b[hit].point()-path.p[hit];
                            double len=d.len();
                            if(len<c->kick_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->kick_cos/1000.) &&
                                !wall(path.p[hit],m.b[hit].point(),now+j))
                                interrupted[k]+=m.w*sat((c->kick_reach+170-len)/320);
                        }
                        prev=std::max(prev,chance);
                        defeated[k][j+1]+=m.w*prev;
                    }
                }
            }
        }
        double speculative=0;
        array<double,MAXP> maxKnown{},meanKnown{},blockReward{};
        for(const Threat& h:threats) {
            double worst=0;
            for(int j=0;j<HORIZON;++j) {
                const Line& line=h.s[j];
                if(!line.on) continue;
                if(slash && j+1==hit && c->block) {
                    Vec delta=line.a-path.p[j+1];
                    double d=delta.len();
                    if(d<=c->slash_reach && delta.dot(strikeAim)>=d*c->block_cos/1000. && !wall(line.a,path.p[j+1],now+j)) {
                        if(h.known) {
                            double retrieve=people[h.owner].active?(prediction(h.owner,j).point()-line.a).len():0.;
                            double reward=(duo?BLK_D*BLKM:1.)*(9.5+8.9*sat((retrieve-900)/3500))/(1+0.095*std::max(0,r.follow));
                            blockReward[h.owner]+=reward*h.weight;
                        }
                        break;
                    }
                }
                bool clash=c->clash && own[j].on && (own[j].a-line.a).sq()>4*c->dart_r*c->dart_r &&
                    segmentSq(own[j].a-line.a,own[j].b-line.b)<=4*c->dart_r*c->dart_r;
                double d2=segmentSq(line.a-path.p[j],line.b-path.p[j+1]);
                if(clash) {
                    if((line.a-path.p[j]).len()>dartRadius+c->dart_v*0.72) break;
                }
                double pad=h.known?(h.returning?620:300):430;
                if(d2<(dartRadius+pad)*(dartRadius+pad)) {
                    double d=std::sqrt(d2);
                    double risk;
                    if(h.known) {
                        risk=d<=dartRadius ? 1+0.30*sat((dartRadius-d)/350) : 0.65*sat((dartRadius+pad-d)/pad);
                        risk*=118./(1+0.15*j);
                    } else {
                        int freeTicks=0;
                        for(int u=std::max(0,h.signal);u<=j;++u)
                            if(path.st[u]==S_FREE || path.st[u]==S_RECALL) ++freeTicks;
                        double reaction=freeTicks<=1?1.:freeTicks==2?0.85:freeTicks==3?0.54:0.31;
                        double threatScale=enemies>1?48.:46.;
                        if(n==4 && (path.st[j]==S_THROW || path.st[j]==S_THROWN)) threatScale*=1.7;
                        risk=threatScale*reaction*sat((dartRadius+pad-d)/(pad+250))/(1+0.055*j);
                        if(h.view>=0 && h.view<=HORIZON) risk*=committedSt(path.st[h.view])?(duo?dshEff(h.owner):FFA_DSH):(duo?FRE:1.);
                    }
                    if(enemies==1) risk*=1-0.92*defeated[h.owner][(DEFL>0 && !h.known)?std::clamp(h.signal-int(c->delay)-1,0,j):j];
                    else if(!h.known) risk*=1-0.8*defeated[h.owner][std::clamp(h.signal-int(c->delay)-1,0,HORIZON)];
                    if(!h.known && h.signal-c->delay-1>=hit) risk*=1-0.96*interrupted[h.owner];
                    worst=std::max(worst,risk);
                }
                if(clash) break;
            }
            if(h.known) { maxKnown[h.owner]=std::max(maxKnown[h.owner],worst); meanKnown[h.owner]+=h.weight*worst; }
            else speculative+=h.weight*worst;
        }
        for(int k=0;k<n;++k) value+=blockReward[k]-0.48*maxKnown[k]-0.52*meanKnown[k];
        value-=speculative;
        array<double,MAXP> rushRisk{};
        for(const Rush& x:rushes) {
            Vec d=path.p[x.time+1]-x.center;
            if(d.sq()>(c->slash_reach+450)*(c->slash_reach+450)) continue;
            double len=d.len();
            double cone=x.aim.dot(d)/std::max(1.,len);
            double aimFactor=0.35+0.65*sat((cone+0.15)/0.65);
            double risk=sat((c->slash_reach+420-len)/830)*aimFactor/(1+0.09*x.time);
            bool blade=people[x.owner].ready<=x.time;
            if(!blade) {
                bool lethal=pitBehind(path.p[x.time+1],d,now+x.time+1);
                risk*=lethal?1.65:people[x.owner].ready<x.time+c->kick_stun?1.05:0.55;
            }
            risk*=1-0.9*defeated[x.owner][x.time];
            if(x.time>=hit) risk*=1-0.94*interrupted[x.owner];
            if(!blade && (r.action==A_RECALL || path.st[x.time]==S_RECALL)) risk*=1.55;
            if(slash && hit<=x.time+1 && hit>=x.time-2) {
                int ahead=x.time+1-hit;
                double slide=ahead==0?0:ahead==1?c->dash_v-2*c->acc:ahead==2?2*c->dash_v-3*c->acc:3*c->dash_v-3*c->acc;
                Vec counter=x.center-x.heading*std::max(0.,slide)-path.p[hit];
                double l=counter.len();
                if(counter.dot(strikeAim)>=l*c->slash_cos/1000. && l<c->slash_reach) risk*=blade&&ahead==0?0.58:0.13;
            }
            rushRisk[x.owner]=std::max(rushRisk[x.owner],risk*x.weight);
        }
        for(int k=0;k<n;++k) value-=rushRisk[k]*25.;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || !e.enemy || e.dist>8000) continue;
            double risk=0;
            for(int m: {0,1,2}) {
                const Model& model=e.model[m];
                double worst=0;
                for(int j=1;j<=HORIZON;++j) {
                    const Body& opponent=model.b[j];
                    if(opponent.st==S_STUN || opponent.st==S_SLASHED || opponent.st==S_KICKED) continue;
                    bool blade=e.ready<=j-int(c->slash_pre);
                    Vec d=path.p[j]-opponent.point();
                    double d2=d.sq(); double reach=c->slash_reach;
                    if(d2>(reach+550)*(reach+550)) continue;
                    if(wall(path.p[j],opponent.point(),now+j-1)) continue;
                    double strength=blade?29.:10.;
                    if(!blade) {
                        if(pitBehind(path.p[j],d,now+j)) strength=duo?42.:31.;
                        else if(e.ready<j+c->kick_stun) strength=22.;
                    }
                    double danger=sat((reach+550-std::sqrt(d2))/720)*strength/(1+0.09*j);
                    if(strike && j>=hit) {
                        Vec target=model.b[hit].point()-path.p[hit];
                        double l=target.len();
                        if(l<reach+150 && strikeAim.dot(target)>=0.48*l) {
                            danger*=1-0.86*sat((reach+150-l)/340);
                        }
                    }
                    if(r.action==A_THROW && j>=c->throw_pre+1) {
                        bool connected=false;
                        for(int i=int(c->throw_pre);i<j;++i) if(own[i].on &&
                            segmentSq(own[i].a-model.b[i].point(),own[i].b-model.b[i+1].point())<dartRadius*dartRadius) { connected=true; break; }
                        if(connected) danger*=0.22;
                    }
                    danger*=1-0.90*defeated[k][j-1];
                    if(j>hit) danger*=1-0.95*interrupted[k];
                    worst=std::max(worst,danger);
                }
                risk+=(m==0?0.46:m==1?0.25:0.29)*worst;
            }
            value-=risk*e.confidence;
        }
        if(focus>=0 && people[focus].ready<4 && nearest<7300 && !hiddenFrom(focus,now)) {
            Vec radial=(prediction(focus,0).point()-here).unit();
            value+=2.2*std::abs((path.p[4]-here).dot(radial.left()))/1000;
        }
        if(r.move.sq()>0) value+=0.08*r.move.dot(previousMove);
        if(r.turn>=0) value-=0.14;
        return value;
    }
    bool tryIntercept(Route& best) const {
        if(!INTERCEPT || obs->me().st!=S_FREE || obs->my_dart().st!=D_HAND || !c->clash) return false;
        const int release=int(c->throw_pre);
        if(release>=HORIZON) return false;
        bool replaced=false;
        const Vec oldMove=best.move;
        for(const Threat& threat:threats) {
            if(!threat.known || threat.returning || threat.weight<0.30) continue;
            bool incoming=false;
            for(int j=release;j<std::min(HORIZON,release+8);++j) {
                const auto& line=threat.s[j];
                if(line.on && segmentSq(line.a-here,line.b-here)<(dartRadius+400)*(dartRadius+400)) incoming=true;
            }
            if(!incoming) continue;
            for(Vec move: {Vec{},oldMove}) {
                Route route{move,{1,0},A_THROW};
                Path path=routePath(route);
                Vec origin=path.p[release];
                double travel=0;
                for(int j=release;j<std::min(HORIZON,release+6);++j) {
                    double speed=std::max<double>(c->dart_vmin,c->dart_v-(j-release)*c->dart_dec);
                    const Line& line=threat.s[j];
                    if(line.on) {
                        Vec midpoint=(line.a+line.b)*0.5;
                        Vec aim=(midpoint-origin).unit();
                        Vec from=origin+aim*travel,to=from+aim*speed;
                        double radius=2*c->dart_r;
                        // Require a physically reachable collision in front of the owner.
                        if((from-line.a).sq()>radius*radius &&
                           segmentSq(from-line.a,to-line.b)<0.70*radius*radius &&
                           (midpoint-path.p[j+1]).len()>dartRadius+200 &&
                           !wall(origin,midpoint,now+j)) {
                            route.aim=aim;
                            Shot defense{aim,0.,threat.owner};
                            // The ordinary threat evaluator credits protection on this exact route.
                            // Exchanging darts also disarms the attacker and can put its dart far away.
                            route.value=evaluate(route,defense)+13.0;
                            if(route.value>best.value) { best=route; replaced=true; }
                        }
                    }
                    travel+=speed;
                }
            }
        }
        return replaced;
    }
    Action decide(const Obs& o) {
        wallSlides=0; obs=&o; now=int(o.t); lag=std::min(now,int(c->delay)); seat=o.seat;
        here=pos(o.me()); history[now%HIST].me=o.me(); history[now%HIST].dart=o.my_dart();
        Action result;
        if(!o.me().alive) return result;
        const auto started=std::chrono::steady_clock::now();
        const i64 cpuStart=thread_cpu_100ns();
        trackPeople(); duo=n==2 || (DUO && enemies==1);
        contactObservation(); throwResponse();
        threats.clear(); rushes.clear();
        for(int k=0;k<n;++k) if(k!=seat) {
            bool multi=people[k].active && (obs->d[k].st==D_BACK || obs->d[k].st==D_CALL || obs->d[k].st==D_RISE
                || (obs->d[k].st==D_OUT && obs->d[k].left<4000));
            if(multi) {
                knownDart(k,0,0.37); knownDart(k,1,0.20); knownDart(k,2,0.16);
                knownDart(k,3,0.095); knownDart(k,4,0.095); knownDart(k,5,0.08);
            } else knownDart(k,0,1);
            if(people[k].active) { imagined(k); prepareRush(k); crossfire(k); }
        }
        recovery=1;
        if(o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE) {
            Vec item=pos(o.my_dart()); double myDist=(item-here).len();
            recovery=1-0.64*sat((myDist-1900)/3200);
            for(int k=0;k<n;++k) if(people[k].active && people[k].enemy && people[k].ready<7) {
                double enDist=(item-prediction(k,1).point()).len();
                if(enDist<myDist+500 && enDist<3300) recovery*=0.45;
            }
            if(pit(item,now+3)) recovery*=0.62;
            if(duo || !REC_DO) recovery=std::max(recovery,double(REC_FLOOR));
        }
        updateStrategy();
        pressure=0;
        if(focus>=0 && o.my_dart().st==D_HAND) {
            const Person& target=people[focus];
            pressure=sat((target.ready-3)/9.)*target.confidence;
            for(int k=0;k<n;++k) if(k!=focus && people[k].active && people[k].enemy && people[k].ready<7 &&
                people[k].dist<5900) pressure*=0.39;
        }
        bool armed=o.my_dart().st==D_HAND;
        bool free=o.me().st==S_FREE || o.me().st==S_RECALL;
        bool cancel=c->dash_slash && o.me().st==S_DASH && o.me().timer>c->dash_post && o.me().timer<=c->dash_t+c->dash_post;
        bool canMove=free || o.me().st==S_THROW || o.me().st==S_THROWN;
        if(!canMove && !cancel) { history[now%HIST].action=result; return result; }
        Route best;
        Shot shot; int dbgSkip=-2;
        if(armed && free && focus>=0 && nearest<c->range+3500) {
            flight[0]=0;
            for(int j=0;j<FUTURE;++j) {
                i64 speed=j<c->throw_pre ? 0 : imax(c->dart_vmin,c->dart_v-(j-c->throw_pre)*c->dart_dec);
                flight[j+1]=std::min(double(c->range),flight[j]+speed);
            }
            for(int k=0;k<n;++k) if(people[k].active && people[k].dist<c->range+3500) prepareEvasion(k);
            shot=aimShot(here+vel(o.me())*(c->throw_move*0.01*c->throw_pre));
        }
        array<Route,5> beam{};
        int evaluated=0;
        bool budgetSpent=false;
        vector<Route> pool;
        auto consider=[&](Vec move,int action=A_NONE,Vec aim=Vec{},int follow=-1,int parry=-1,int turn=-1,Vec after=Vec{}) {
            if(budgetSpent) return;
            if(++evaluated%12==0 && cpuStart>=0) {
                i64 used=thread_cpu_100ns()-cpuStart;
                // Some systems report thread time in coarse ticks. A single thread cannot
                // spend six milliseconds of CPU in less than five milliseconds of real time.
                if(used>=BUD && std::chrono::steady_clock::now()-started>=std::chrono::microseconds(BUD*5/62)) {
                    budgetSpent=true; return;
                }
            }
            Route r{move,aim,action};
            r.follow=follow; r.parry=parry; r.turn=turn; r.after=after;
            r.value=evaluate(r,shot);
            if(ROLL_W>0) pool.push_back(r);
            if(r.value>best.value) best=r;
            if(turn<0 && follow<0 && (action==A_NONE || action==A_THROW)) {
                for(int j=0;j<(int)beam.size();++j) {
                    if(beam[j].value>=r.value) continue;
                    for(int u=int(beam.size())-1;u>j;--u) beam[u]=beam[u-1];
                    beam[j]=r; break;
                }
            }
        };
        vector<Vec> dirs;
        dirs.reserve(40); dirs.push_back({});
        int stride=n>4?4:2;
        for(int i=0;i<32;i+=stride) dirs.push_back(compass[i]);
        if(focus>=0) {
            Vec toward=(prediction(focus,2).point()-here).unit();
            dirs.push_back(toward); dirs.push_back(toward.left()); dirs.push_back(toward.left()*(-1));
            if(pressure>0.2) {
                dirs.push_back((prediction(focus,6,8).point()-here).unit());
                dirs.push_back((prediction(focus,7,2).point()-here).unit());
            }
        }
        dirs.push_back((home-here).unit());
        if(o.my_dart().st==D_GROUND) dirs.push_back((pos(o.my_dart())-here).unit());
        if(canMove && n<=4 && (flank>0.18 || (now>=c->col_start && land(now).wallNear[land(now).index(here)] &&
            land(now).room[land(now).index(here)]<600))) {
            for(int j=0;j<32;j+=4) {
                Vec d=compass[j]*0.52;
                consider(d);
                if(shot.target>=0) consider(d,A_THROW,shot.dir);
            }
        }
        for(size_t i=0;i<dirs.size();++i) {
            Vec d=dirs[i];
            if(canMove || !i || (cancel && i%2==0)) consider(d);
            if(free && focus>=0 && nearest<(armed?4700:3200) && n<=4 && i) {
                for(int delay: {2,4,6}) {
                    Vec at=here+d*(c->run_v*delay);
                    int impact=delay+int(armed?c->slash_pre:c->kick_pre);
                    if((at-prediction(focus,impact).point()).sq()<2200*2200) consider(d,A_NONE,{},delay);
                }
            }
            if(armed && free && c->block) {
                int slot=-1,frame=-1; double priority=-1;
                for(int u=0;u<(int)threats.size();++u) {
                    const Threat& h=threats[u];
                    if(!h.known || h.weight<0.30) continue;
                    for(int wait=1;wait<=6;++wait) {
                        int j=wait+int(c->slash_pre)-1;
                        if(j>=HORIZON || !h.s[j].on) continue;
                        Vec intercept=here+d*(wait*c->run_v);
                        double dist=(h.s[j].a-intercept).len();
                        if(dist>c->slash_reach+120 || dist<dartRadius-260) continue;
                        double score=1.0-std::abs(dist-0.78*c->slash_reach)/c->slash_reach-0.06*wait;
                        if(score>priority) { priority=score; slot=u; frame=wait; }
                    }
                }
                if(slot>=0) consider(d,A_NONE,{},frame,slot);
            }
            if(shot.target>=0 && (i<=1 || n<=4 || i%2==0)) consider(d,A_THROW,shot.dir);
            if(free && !o.me().cd && i) {
                consider(d,A_DASH,d);
                if(c->dash_slash && focus>=0 && nearest<6600 && (armed || people[focus].ready>2 || now>=c->col_start)) {
                    for(int moved=1;moved<c->dash_t;++moved) {
                        int follow=int(c->dash_pre)+moved;
                        Vec expected=here+d*((moved+1)*c->dash_v);
                        if((prediction(focus,follow).point()-expected).sq()<2700*2700)
                            consider(d,A_DASH,d,follow);
                    }
                }
            }
        }
        if((free||cancel) && (nearest<5000 || !threats.empty())) {
            Route r{{},{1,0},A_MELEE};
            Path p=routePath(r);
            int hit=int(armed?c->slash_pre:c->kick_pre);
            bool skipM=false; dbgSkip=-1;
            if(DSL_P>0 && duo && focus>=0 && (cancel || DSL_F>0)) {
                double inr=0, ws=0;
                for(const Model& m:people[focus].model) { ws+=m.w; if((m.b[hit].point()-p.p[hit]).len()<c->slash_reach-DSL_D) inr+=m.w; }
                skipM=ws>0 && inr/ws<DSL_P; dbgSkip=skipM;
            }
            if(focus>=0 && !skipM) consider({},A_MELEE,meleeAim(p,hit));
            if(armed && c->block && hit>=1 && hit<=HORIZON) for(const Threat& h:threats)
                if(h.known && h.s[hit-1].on) consider({},A_MELEE,(h.s[hit-1].a-p.p[hit]).unit());
        }
        if(cancel && focus>=0 && nearest<6600) {
            int remaining=int(o.me().timer-c->dash_post);
            for(int delay=1;delay<remaining;++delay) consider({},A_NONE,{},delay);
        }
        if(!budgetSpent && canMove && n<=4 && nearest<9400) {
            auto shortlist=beam;
            for(const Route& r:shortlist) if(r.value>-1e15 && r.value>best.value-18) {
                for(int u=0;u<32;u+=4) consider(r.move,r.action,r.aim,-1,-1,4,compass[u]);
            }
        }
        if(free && c->recall && (o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE)) {
            consider({},A_RECALL);
            if(o.me().st==S_RECALL && o.me().timer<HORIZON-2)
                for(int i=0;i<32;i+=4) consider(compass[i],A_RECALL);
        }
        int dbgRoll=0, dbgTop=0; (void)dbgTop;
        if(ROLL_W>0 && (duo || (ROLL_F>0 && n<=4)) && focus>=0 && nearest<ROLL_D && !pool.empty() && !budgetSpent) {
            std::sort(pool.begin(),pool.end(),[](const Route& a,const Route& b){ return a.value>b.value; });
            static array<Game,RMODES> st; array<double,RMODES> w{};
            if(rollStarts(st,w)) {
                double top=pool[0].value; Route pick=best; double pv=-1e30;
                double marg=(ROLL_X>0 && duo && (pool[0].action==A_MELEE || pool[0].follow>=0))?ROLL_X:ROLL_M;
                int alt=0;
                for(int i=0;i<(int)pool.size();++i) {
                    if(pool[i].value<top-marg) break;
                    bool strike=pool[i].action==A_MELEE || pool[i].follow>=0;
                    if(i>=int(ROLL_K)) { if(marg==ROLL_M || strike || alt>=int(ROLL_A)) continue; }
                    if(!strike) ++alt;
                    double v=pool[i].value+(duo?ROLL_W:ROLL_F)*rollValue(pool[i],st,w);
                    if(v>pv) { pv=v; pick=pool[i]; }
                }
                best=pick; dbgRoll=1; dbgTop=(pool[0].action==A_MELEE || pool[0].follow>=0)?1:0;
            }
        }
        bool intercept=!budgetSpent && tryIntercept(best);
        if(best.action==A_THROW && !intercept && !budgetSpent) {
            Vec release=routePath(best).p[c->throw_pre];
            Shot corrected=aimShot(release);
            if(corrected.target>=0) best.aim=corrected.dir;
        }
        if(best.action==A_THROW && !intercept && shot.target>=0) ++learned[shot.target].thrownAt;
        if(best.action==A_THROW && !intercept && shot.target>=0 && people[shot.target].ready>4) ++learned[shot.target].thrownUn;

        if(best.action!=A_RECALL) { result.mx=ir(best.move.x*1000); result.my=ir(best.move.y*1000); }
        result.ax=ir(best.aim.x*1000); result.ay=ir(best.aim.y*1000); result.act=best.action;
        previousMove=best.move;
        history[now%HIST].action=result;
#ifdef HB_DBG
        if(result.act==A_MELEE) { ::g_hdbg[0]=now; ::g_hdbg[1]=dbgRoll; ::g_hdbg[2]=dbgTop; ::g_hdbg[3]=budgetSpent; ::g_hdbg[4]=int(nearest); ::g_hdbg[5]=cancel; ::g_hdbg[6]=best.follow>=0; ::g_hdbg[7]=int(pool.size())+1000*(dbgSkip+2); }
#endif
        return result;
    }
};
}

DART_MAIN(Bot)


#pragma pop_macro("DART_MAIN")
// ---- hunch weights: MLP 1968-256-128-4, per-row weight-shared codebooks (W1 4-bit, W2 6-bit), fine-tuned with
// the codebook assignments fixed; float32 codebooks/biases/W3 then the indices, bit-packed LSB-first, 20 bits per
// character (code point - 0x10000) ----
static const int HW_IN=1968,HW_H1=256,HW_H2=128,HW_OUT=4,HW_K1=16,HW_K2=64,HW_B1=4,HW_B2=6;
static const char* HW_Q=
"𗐭𮯏󜢝񇈻𻲨򙨯񌊼󌗴򮪸𺯂󏊑񚖻􋮌򭽗򻂺񋂐𲰂󪎺󐠌񫚣򓰾򈷋򇔼񌧭𲿌𞏍󝭜󉓛񫲵򫣧򩖼󌠁󙰷􎯄󑺅񻁻񛯢򠧺󺊻󊱻񕁬񍎩󈒪񿿓𣯾񊃞򪼼񌞚񎥴򥏊󞁸󅿳𛳖󇩤񻖼󌦶𩦥𙯈󕊛񢕋𛰦󿕿𞊻󋣩򾩩񨮭򸩉􁴳𣮃󮨶󐠻񌈄򮒷񀏅󘹞􃶃󣳑񄼉󲾿󎱻񾖁󦯧󱘚񔧻􋶯񏃪򹺽󌴒𛑋󋯂󇅪򴐓󣱫󤰐򻰼񍏌𪳾򢏙󯅁񙥳񓸯򕦈𶜾󏯻񇼎󉯤󮗻񍻋򫶌𣂐󴲽󌬄𲥋𽯁󄠙𫛋񓰕򷁣񼘼񌻶򷉪񏏓󨺲🍃􃸉򈾒󽜾񎺠󻈊񻯎󝒍򥋋򛲸򭃔񢲼󌠯񀦟򀯅󒉶񥝋𫯢򐽈𬾻󊞅􍢏񽎯󊕮򿬓򓰉񎯙𣤼񌟿𰟎𥏌􉏉񈶻󋼍򥏨𘶾󍻧򞲺󰯘󡖰𖑻񛲥𗓻񝶼񋄤򙩢󧏆󜠓񝵓򃴜󀙱󅼽񍻷򪥅𺏩􈇰𢊓󛳝󑄰󧦼󌪍󣛃񩯈󖲌񿓫󫰽𞫘򊢼󋲎򕨔󈮵򰷐򅎛􃬚򺐀󛬻񌁞󳾍񭏃󗽒񳲣񃳃󪓭𫪼󌯴𞤾򕯊󘞗񋌻𻱡𽊬񑶼󋾤󦀻󲮹󀒒􀾻򣨓񸈏􉠻񋲊򑩡􀏁󔵷񦿳񣲀󑨡􃄼󏅒򍱾󠯪󲺳𳔋򫷥򣪶󹲽󍓰𓘒󾯎󍞆򳵛󣩿󍙣򰈼񍌉򘐱󕏚󯡽􈌃񳹍򽀈􅴾񏍡𢒆󆯎󜕻󾲋񫲥򗞚򀦼󌖦򅭪򹯂󏔒󗻫􋮒󬧩𜂺񊬔񌱞󌎹󐀉󓡳򃰵򂥰𣠼񌨀񉯱􎏍󝉩󎹛񛲲򤟭󹎼󌛲󠙘򖯃󑁗󛇛񋯃񚎓𭢻󉜶𞩦񀎴󌁖𜦓𣰗񠕾𺼼񌡬򆭷򬏊󝴸񊝣󻷛󵭜񯮽󌿂򑵠񋯈󜻋𥇋𻲹󂰦󧒻󌫽󈐊􏯆򶡽񧋻󳯴񋺄󿬽񋃵񘇜𺏐󥤊𢞓󓷕󪤿򬚼󌮳󣃶󂯉󘎒𲠫𛱚𽴵򿲼󋽜𸱸򡮹򽌂򼓻󣩩񶨛򚄻񋲡񷅗򡏁󕆕󻷣񃲇󗝄񛜼󌶪󆑗󈯋󚐀𹁛𻲊񸗹򦦼󌏀󂖅󮯀󋸞򘥋𻭄󣥀𦪹񋍿􉏥򥎻󑙛򯺣񣱊򏇞󿨼񌭴󶲿񄯠󨀪􏀋󻳗󊡘𦒼󌜕񇩚򪯄󋅶򨇋񛰏򩰟򥌺񋽸𧄛𣎸󓻏񺅳􃲧𭧰񞰽񍦺񞂌󧏠󸗿򐬫񛸃󏟳񞊽󍗔򡝡󚯏󚾒򭋻𛰢򭆋􂞺񌑛򶃤󟏉󢗁򕝳򳵛󪹹𢬽񎅑򠭰𫏫􂹪񎓃򻳛󏶹􏖼󌩫򸽶󉯈󖃁񛡋򫰳𖪔󦎼󋮨򽧒𴮳򭰆򺪛񳬨󎚙󓸻񌅕󔜺򗏄󘕣𗂓񣳃𪾿񆦾󍮩󩻡󫯌󢑐𵍋󻲈񚷛𢖼󊵥󕧛񊯇󈥡򁆋󃳧𑹫󁖼񋻂𩰣󋎔󟹭񓋓𣵠󠇫񏄽󌸟𧫼򕯌󚛶򺉻󋲋񴿹󽪼󌍩򅡦􄯀󊰚󜀛󋬗񵧟󺜺񋡃𚹲𐎾󑭾󂏓򓱓򘨩񈨼񌯲󌌣󅯸􀻆𮢫󋺒𣃀񪊾󍥪򄔨󡯒󛣈󚣫򛰝񌌆𒀻񌡼񓳃𳏑󥥟󄐓򃷓񑋴󫸾񎤝𻦊񪏸󿟀󏎫󋺖񎡦󗒾󍻔񠏙󻯘󢋩񶘻𻲷󣣙󼾻󋁛񌳳󡏇󝒐񵋳񓵕󑶚𶰽񎇞󽘜򗏮𐁛򩃔񋯶񊂬󽪽󌾦󦉓򭮻󑐶󿣫򻱍󠖊񢾻󌰈󝱛󆯀󎮹񉙫𻮆򨽸󄈻񋀾򘻭򛏀󝻊򰄓𣷥󷇥򓢼󌵵󅰵𙯋󙳱򂟫򋲀񞦈񒊼󌁲􂥋𨮾󉎛񍝛򛪵𑎱󇰻񋩀򼮚󸏀󔤅񍒓򳲌󙼻񑔼󌷘񚷅򿯌󚼺𸄻򛲔򆈳򖺼󌑬򔎓򓯁󍤗򚀛񫮇򞁂򻊺񋄒􃇲𨎺󐶻񢍓򳱄򋹆񞔼񌮴𗚪򜯮󹚤񘨋񛸝󩕿񽖽󍠈󮑥􍯒󝷲񨲛􋱀񟞙󩀻񌗔񡕂󽏏󤄶𭆃󓶒󴳸󩜽񎋽񂅕󱏬󞲰񼴫󛳐󃠛򵦼󌦊􂁜𼯇󕇷󩻻𫰡󲏫񞊻󋤪􉀿󂮬򼓏𮜓򣮌􂉎񺌻񌋫򣃦󭏆󛄼􏃃󋳚󎋧󎖼󌧷񂰋𤯈󕛹򤏛􋰧􄙢𺲻󋥀򬦈𬮬򹘏򜥣񃭬󢒪򢸻񌆿񟔋𗏅󘡁񙮓󓳀𽙌񼆿󎱈􉄔􀯤󬻰𛬫򫶆񀁍񨾽󌪩񔀐􈮽򾹟񒔳󳱃󴻧𵰼񍍫򕩎򟏙󮞻򝔃񃸹𥺫󣄿󌶌򹍺󞯋󚁶񢌫򛲈񳙦񂚼󌍥򲖘􋯀󋂿󬯛񫬣𖁡󅂷񋅗񁜪󎎺󐡽𦃃򣱁򎧅󹌼񌱀󭺷򬯰󶐑򳳛󻷵򜂠񈶽󍅻򒂳󎯌󐁅񜏛󫩄񆮩򚄼񌮗򑙞𲏑󩣧񪙳𓷶񹯕񯰾񎽚󎺖󑏹󝵘𣳻񛳂򷶫򞶼󌣩𕻭󊯇󔈝󡪋򋰕󜿝򂺻󋊬󔖪󀎚󄤽򏛃򓯅𥹝𷰼񌒴񇙰򜏈󜧿󃬳󛾘񕷴􉢾󍮾񸄧🯛󤹖󀳫񫴡򱓏򦮼󌥍񑋎󙮹󊲊🈛򳲆𑙺񏌽񍞡򛭥򺏙󳷽􎿓񓻣𥪮𻺿󎜟󈱞񮯜󨤌񳆛󻴩󐄾񅖼󌎧񊋟񅮭󐁓󧃃򓱢􇜵񞐼񍍭񧋶񥏚󱒟򁧳򣹹񯳴򉀿󌼙򠷼􇯍󛱤󢑛򛲞򒲟򷆼󌓺􇆸򌯁󎓖񫸋򫭾򻻘򬢺񊿭𵍏󀎺󐁏򼅣󣰶򃿒𪘼񌯪򰝨󝯍󛶠򐋋󛲠򖬤􌾼󌖽󠪸򞯂󏟋򟼫􋮥𵳎𺚻񈱦􇹢󃎲󋃂񃦃󳰇񋸮𾠼񌟹򜐘񨏌􀾥󣸋񫺍𼃁󿦾󍹦󞩒򠯙󣺕񭱻􋳙𥡉񒺼񋛎􇌤𷏈󡕐򤵃𳶆򷴫󧈽񎄳󃳥𕏥󺝉񣀓񛾉󴟶󨮾󎣭񕥾󷯠󨚄򿀻񛴎󎸥򅚼󌄿񠢢򶮪󐲁򻭳𣲣𫤔𜐽񍝍򃎰𲏜󰾽󠧃𣺩󥺛񯺼󌰀򷏱򡯊󘻞򆡫󛱭񍙪򲮼󌃅򣳻񹮻󂠚񉜫󓨓񵠔󥔻񋷫󃜒񕏂󖇎󤡣𣲊󞚯󇤼󌻆򏍐󫯌󚰱󏎛򫲒򄸸򒶼󌑦񹐋񫯁󌴥񨸋󋭪񣞕񰖺񋈻󬞗󓎻󑓟򥫣񓱔򝃸𣜼񌱓󵽸𩯶󻃿񙢛򛹁󳚨򚆽󍚩񨽶񽯐󜸪󈎛󋬲򾑵󠀻񌃴􄹷𚏋󡝥򵔣𳵐򾈡󅔽񍸠񕹾򕏦󝟡󹖛򫲹򭶕򃾼󌡳𑚧𚯆󓎛󐓋󛰈򾰂🪻󋈙񡝲󊎗󄰸􏢣򓯇𨚏񾼼񌔄򌖛󠏈󜞨𵭓󻳜󐩝񠂼󌪏󦩝񽯈󖩑𰫻􋰷𚾷󢦼󋮟򺩊𤮳򮻭𞬛󳬚󄡿񗜻񌃒򃬜𦏄󗾘𳦃󓳃󫂀񭮼󌯑񆭦򕯊󘨊񳳻󫱣񀅺􎦼󋿐񟀞𚮹򽰂𸈛𓪃򐉎򿠻񋸼򻈠񼏂󖸞🞳񳲠󭦯󎬼󌵇򚜛񎯋󚀌򜠻񫲇񯧤񣊼󌌾󝐴򎮿󉂏񋽫񋪧󡩆򥨺񋡫󾬰􈎽󒓃󕳃󃱘򖨡񶴼񌰹񲡥𸯎󜆲􈾋񻲢򖶟󌖼󌖬򐠡򘯂󏊀򖿋󋮎򯕂񆒺񊳉􊾿򪎸󏊡򿃓񳰱򂶑񟨼񌨛󱅿򋏌󞂺򒬛𻳄򸻣𠒼󌣓񗻸񸯆󓇚󱤻򋰅򽫛򋎻󋉮񛮍򁎝󄶦񩝣򣯇𪡼򅨼񌔃񱇥󐏈󜊮񒏣󛳮󨩌񍪼󌮶𰘣󪯊󘥠򜆻𛱪񃓝󑆼󌀺򸗁񨮺򽹍񉙻󓨳򒠈󖴻񋹃񟔕򅏃󖯨񖐓񓲻񖏦򾢿󎞧񂢹򭯞󩆝񸶛񫴶󏳯񅪼󌩍񤢡𖯄󊲲򁠫񳭀󘉦󵐻񌮴񽷵񚏑󦛺񪂣򳷢𴇥񜸾󌵅󔚭򻯋󚖊񞭋񫲌񺴆󧆼󌌴񊮝񩯀󊑽󓬋𻬂򐡁򫄺񋚿𯚝󙎾󒙌󅌳򳱟򛊷򿄼񌯤𿢣􆯸󺸕򗶛񛹈󪊼򤞽󍤸􅰳򀯑󝅙󚤻󻱇򓘶󓎹񌓲󶗱񬏋󣁠򐢃󳵸󫲡񢨽񎋠𼴩񗏩󝪸򌨫󛲼򲘏񪊼󌢣򀠗򝯆󓗦󘚻򛰇󎯨򙆻󋒂󛈶󞎊󂱻񜥃򃮰𘹅𷀼񌏴󍮎񳏇󜜤𖩣󋳛󐰒񒮼󌪒􃏍󦯈󗉐򞥫󻱍𷂔󔞼󋻆󒥃𮮸򺧐󙓛𓬇򿃁񠴻񌄨𽲑񄏅󘗏񭒓򣳊𙋙𔢾󍳃񤫧򏯑󠭔񊎻󋳝󌊱򙚼󌠣򷌕񅎰󝂩􃖋𛯀񯓕񐠻񌩣󊻟񫏑󩘏򧘳򳷗򐪢𲰾󌿋񟖦󷯎󜡆󪭫򫲬򤒭򑎼󌝜򔥲󺯄󑌨󔻻󋮦򒻯񌾻󉿈􊯲󙎱󋩁􇰣􃰙񤴮򕔼񌬨􎦆󙯵󺈲񭠛򻹈𔽾򑆾󍦜𝆏𞯕󛙔𺦻񋰷񪈦򉀻񌤊򪩃񕏐󦥊񦩓󣶦𠖰𵰾񎔽􏋏🏬󽕌񀥛񻹎󦘴􏢽󍤢􇖅򯯓󜯦񌴻񋰩񺯈񪄻񌌨񽰭򊏋󤉗򚢃򣶣񃴎򻠾񎮡𮜩򖏱􌳓󦜣𻳝󏺉󽾼󌩏󆱣񵯈󖮕𖨫󛰹𘃿򯢼󋫐򫃜󾮱򫕱򍚓򣭐󒱑񨀻񌃩񅙛󵏄󗷺񿉓􃳁񨤯񍲿󎫋󨾄𴯣󰖿𷡛򻶰񔼧𻮽󌾂򛵯􈯄󅴈񴣣򃱳𑵌󢀽񍒽􁂕􈏙󮠣򛓣􃸨򚪀􊠾󏩊𬠵񚯬󶢴򄼫󋷩򣺚󀎽󍇆󍂔􁯌󎢠񝖫󳪉񧌶񔄼񌼉􇶢񴏒󪔦󯊓񳸤򡩹󗼾񏇪񫞰󼯮󴓗񎬻񻷖񻽅𓒽󍉳񠋒𓯋󒩙򍿛򛮶󚘺񮰻񌫇񜳢󳏑󧙛󇜓󃷨񑒶򍌾񎹺􊣖𵏶􁒓񙏻񫺠􍉜񾲽󍶙򵆺򕯓󞯝򋓫񫱝󧙰򠊻񋫺򛾹򨏄󜗋󑂃𣴦򂺬򺔽񍴎󗬺񪏠󺊛𢍃𛺌񍡪񀪾󍸊񒌈򂯛󨕝󊭻𻴠󼨽񉎼󌊲󣜩󗮪󓣟󃗣񣴅򇜰󀐽񍭏򇶞񉏠󴫡𽈣񣻈񵦣𽊿󎹎񮘿򙯨󱑁񎄫󫷁񛏴񎖽󌹎󋩇򳯇򽤉󰆛󓱑󠘌󗴼񍋚񔚜񳏘󯀉񫘃𳸆򳉕񸴾󏡪􁧼󗯭󴳮񫗋񫷡򟖭􆎽󍂍򫼕𩯊󓑁񀎋𛨝򩅥􂜼񌾏𒬫򪏔󫻈񃧓󓸕򨤙󇐾񏥋󴗭񔯍󜈍🧻񫲥򛨖􎞼󌚉򖇳􉯃󐜓񘇻񻮳𶛵򒾻񉵵󴓣󤎵󍣞򰒃󳰞񠹉񢘼񌠬􉿛򐏍󻚙󖛻񋹜󻬕󏦽󍤬􅼀󍯒󟛎򩻻󻱴󁎀󘺻񋮁񬋪𭏈󝋺򕡃𳴝򭥌𾠽񎂧򑏑󴏥􁐣𰁃򋻤񿁤񘎾󎋌򧔆񪯝󨆎𹯛񛴵󝜡򚚼󊜼񂳛𺏂󜕷󌿳󳴑򉁗󫐽񍨪򐜫򕏠󳤴󯹳򣹼󊑉򇒿󎱫򃹠񽯨󲠃񒔋𻶻񇈳񥲽󌱡𻨄󶯃򝚌򕃓񃲂󨽝󔨼񍊠󀌨󒏗󬙢󭳓񓸧򪘁񅴾󌷐񐝉񌯌󚧃󽌛򋲐򆃂𙮼󌐉󲥀񷯀󌍒󙸋򫭉􋅏𷶸񋋠򱯌𫎻󑉤󾷣𳱏򔗔񶔼񌲋󛊳󯯖󢒆🬻򛳮󓤀񎪼󌧧𸖡򿯇󓓨򕱫􋯷򇮌􇊻񉌐󺤀񆎹󑼐񧫃񳲄󸓓󪀼񍑻󳉔󄏛󞅲󫄛𻲿򴆌񤮼󌡿󸲁𝯅󒬬𢾛󻯫򘄢󷮻󊣯󐍪򨎯󊭊򓭓񣰇񊎱񨈼񌝱񹙙񦏊󝎜򤱓􋳩󛭒򷪼󌫢𹱾𣯉󗎔󙯻󫱅𩓺򬆼󋴡󂢮򵮶򶭰򍋫􃬡󐥹𖰻񌈪񮙊󕏆󙚛􍃓򓳎󓨝񶶾󎙕񀜟𸯟󭕤򬘫󛶄𒿱󈮽󍀸򜣑𢯉󋟠񥖓𳱓󐚗󕀼񍊟򰪦񺏘󭯐񷋃򳸮򻲥򞠾󎾉𲡺񜯦󳇑󵴛򋷰򢟴򱢽󍌷􁈷󟯐󘺬󊎫񻪔򺚽񂘼񍃟񠔇񼏓󫇪򢓓󓷹񼾔󇌾񎭊򦍁󁯭󵣰񆳫󛸍󌠫񉪽󍞶񺬜𾯒󛧔𲯻𫮠򯇄𺈻񌩞񬨞򔏒󧏹𣿳򓷇𚡁𕤾񎜱򬸦􅏫􅣮𥣛󛺜𱴋󜮾󍱲񔞲󣯗󠌀􏰛򋲖􊞲󀖻񈓓𶸮򬏄󜙜󚤓󳴠򜖰󺔽񍹫󄰑󷏣󿓗󌲓񫵂𙉘󺶽󌴹򪝒񂯊󘣉𮱋𻱝𻺪󪂼󋾧𽗦􅮹򹞸󞐛𳭟󥪲󮰻񌉀󵇵񗏄󘽾񢧳򣴃󪿖򚖼󌰔"
"򄣅􋯊󘮖񘤛򛱤񅯋񩪼󌂩𚓟򑮻󂆏񐈋򃦨񟽺󯜻񋴪󵌖𤏁󕏫󖈓񳲆󝁛󋀼󏅪񬄞񡯧󮬍𿚛򋶭񤡈򩖽󌹏񺐞󢯅󉹥򇿋򓰛򨲞𒼼񍆷󰏫󞏖󫚘􋟣𣸶򵡌򤀾񏐸𷚲󔯯󶁔򁲫􋸳󿵒򸮽󍩰򐏞񫯕󠰰򖱻򋯢󸌇󍬸񌚥򭠽󾏐󨐳𰱣򃶴𛊠𛸾񎗮𑍯􃏪󝦲􁂻𛲼򴎱񶢼󌢏𙓚󣯆󒿯񏰫򻰀򸋐񠲻󋆽񷿋􀎙󄈜󮽃󣯀🫄󉸼񌐩󩸵𬏇󜈰򛒃󻼢򖈇񭆾󎈗񩙨􊯚󤝟󷐋󋲹𺄀󸦼󋤺󱽑򗎼󘃔󁳓󃳭񞲈񋔽񍲓𙂪񾏢󸩕񰌳񣼽󣛒􋢼󌮹𨳁񠯊󘑯򧡻񻱚𹠟󠎼󋾁𷪐𫮺󁔅󞡫򳨿񠆟󩠻񋲏򄚿𙏁󕍐𛠃𓲉󛲽񓤼󌹢񪌇󟯌󚕟󉤋񛲆񩎊񢢼󌋕򁀵𤯀󋢻򱐫𛬣񝶛򃼷񋋈񒪆񵎼󒆺󒀣񳱜򪯏󿸼񌳵򇡦𔯰󸥽𰨛󻸋􌡣󆞽󍟪򌸥𣯑󛉙򙖫𛰡񳫁򒤺񌛓𔠔󳏎󣿡󺄳𓶤𑹪󯔾񎔮𪫊𶏪􂗝􎚻򋺮񇄅󻎾󍶤󮂍􌯕󟾣򀻫󛲎󍭢􊢻񊯦𐖽𜏅󝛶𖟓񓴫򬖿𛠽񎂅𱺻𔏨􁆷򫞣󋶜󭎞񩖼󌰚񫡭𠯊󑓵󩔛񛰩􊽴񯊻󋷳󥻕񍮶򦡤򡦓𫬃𐥇񉜼񌡌𔽋󳏈󖩤򗼣񳲇󭷃􀎼󌱛򨰦򎯊󘵂򉒋󋱨񇑞񎆼󌂪󱄊𚮻󄟵󴒻󻣻𱾨񜴻񋯼𕔤񳏁󔒄󓼓򣱾󕂐񬬼󏤘񮭶񤯭󵴈򖮛󫶸򖿧񭊽󍀘󱄩򱯈󐸣􌜫𳬷񠂷󮰼񌫞򁵁򽏒󨒩󄓃򃷅𿯆򙼾񎲯򻄞񝯍󛾿𚭛򛲨򞔒𷒼󌙤𶾃򩯃󏰭󔘻𻮦𗳷񜚻񊝾􉫉󧎷󎃳򘩃򓰡񩞭򽌼񌢟򥔽򌏌󿫹񢞻񫸦󠶵򮒽󍠖𔤩󷯒󝨭󗞻񋰥񂠢󲚻񋿾𮪼𰏌󣑚򈶓𳵽𑘢􁈾񎏣󢞰󜏭􁽼􌴣򛳚󓊌񇲼󌪫񒮬񽯉󗢸򌯋𛱊𩒊𪺼󋳖򢮩񙮴򪑕󠪋򳬡󆤢󺨻񌄢󳬊󾏄󘚣󵡓󓲻򪣴𞊾󎎤򡇗񸯛󤗗𐢋􋴯􃖽𴖼󌙭󝳁􈯀򶭙򶺳񓱂񧱙𧬼񌽰򂣏򏏔󩐟򅼣񳸔򒯦򚀾󌶔𳜯򍯌󚙍򵧛񻲌񶈆𙾼󌍳򟨩󡯀󋏴񄔫󫬦񑫞򋌺񋗫򫒈𽎼󑚻񔁳𳱇򑌢󊌼񌮎񛇗󳯎󜥼󾜛􋲰򧒔󠚼󌟬󂎖𻯄󑡻򠫛򛯓򋛟𻶻󊠱󰌩򋎮󊑞󧠣񃰆񐷘򨼼񌝶󕪆񬏋󻛭󋬛񻹾𼆸񙢾󎃤񪱔󡯚󨈴󬳋񻳵򒢙򄊼񋮐򆪈񲏇󣪉𘑓􃶀󕱬󙘽񎅠򓙩񠏦󻕑𔀳񛼈򼝖򹂾󎘜򨒒󫯠󪦆񻲋󻵓𖺪𳾽󌋝񾴃񽮷󐕤󊝣󳲻𯁍򲜽񍡫𦁷􊏠󳹒񕋓򓺩𫸍󖊽󌴼󱇛񺯊󙒡򰅫򻱾񡄃򊺼󌇖񯫸񈮽󅥃󏰋񻦱񢐪𿠻񋶹𧥥𱏃󗾡򥟃򃲸𸦈𡤽󌵌񦨿𛯋󙳍􊷋򛲄񩰭𣶼󌊴򐓗𷮿󈮎򳀫󫪌󰹩󋔺񋥼󳄘򣎿󓄝󌔓􃱤򡩗󤐼񌲥񑇄򦯎󛻲󩉻󫲝򑖐񸞼󌒖𝺑󎯁󌮄򖴫𛭤񟷰򿆺񋀸𝟬򥎺󐄡󡮳󳰽򍓻񢬼񌨹󕶩񘏍􂑞񞋛򛺮𹲠򝪾󍯠񯾂𺯘󡣑𢘛󋲘󱰨򏂻񋝜􊿠󭏇󟌰󵥣񃵣󄠃𔜽񎂘􋴝𯏦􊏉󴈳𫳐󆨚𸲼󌧖񓯘񚯈󕧀򡈋񛰯𓰜񋮼󋧡򿿿񰮬򻭻󨸳񓮊󼪥򠼻񌊙𮚲񈏆󙄰񽹣񣳃󕏓򰊾󎑰𪸺񃯢󫅛򊕫񋵒󥋓򰢼󌤖󄯟򆮼󏸃򑔣񃱶𧋛򑈽񍙞򁟆򷏜󲗩򇤣񃺜񪵖󖘿󎳗󀚞󨯨󳠁𭓻񫸄򺰑񌮽󍞉򐴴𵯐󗪇󥤻򻪆񥲣񻼼񍅵𠯦񻏙󭌦򳜣񓸻򣊷𱰾񎱛󡢒𕯍󜁗򏟫󫲧򙏰񦒼󌘦񏢈󨯃󐌕򘩛𛮰񋓕󘊻񈣲񄄸󄎴󌼑󷧓𓰖񞃱񥸼񌠧󈴓񶏋󝨁񈍛󋲼򲥊񖒼󌢔󻷌𾯅󒶾񗷛𫰀򺬧򸆻󋈐𳞚򨎟󅣐񆩓󳯎𦉢󥸼񌒗󐳱󰏇󛃗󑠓򻳚󎟩𘊼󌩙􃿂񻯈󗃐𵪋𫱀𡱬򞂼󋰬􏛊󽮳򩯍򽰣򓭎󔗢񬠻񌅊󈼖󝏄󘍬򋽣󳲸򁩽𗎿󎵕򐸮𺯥󱈘񺻛𛶗񙘆򏆽󌲁򹽓񡯁󁤯𻜣񳰴𑢒𩘽񍖭􂑓󏏜󲢵󡿓𣺻򢴜󵨿󌶯𫩔򂯌󚡕򊼫񫲌񸾡􏲼󌎅󗨉󣯀󋱴𻧫򛬼򾿚𣸹񋝗􃭑򀎽󒡛񨴳𓱠򛿊󛬼񌲳򉝱󥯴󹢻􃆋󫸻􅁬񗊽󍡤𥘄񼯒󛉛󕔛񫱌񹊫򮸻񌘃󽇬󒏍󤊞󏻃󓶣𑑬𒠾񎫛󩌖񚏳󝕋񠋻𻲹򯸲🖼󌢁𕖕򲯆󓊪𭙋򋰃󄞔󯢻󋉶𬼈񖎕󆔠𦉇񣯧𶜦񢘼񌗫򼤜𐏈󛶴𷫃񋳯󢪶􉚼󌮍􀉷󭯉󘙸󲾫𛱟񁤦񰆼󌀈𒰾򏮺󁓽󹄻򳪣򚓶𼨻񋹚򣶏򶏂󖔓񷌃򳲻򌉓񸎾󎏸𲭞򆯠󫫎󪆋򛶌񞮙󲖽󌵸𹿘񠯈󎒰􃌓𳯶󯏆񾴼񍏙򲄿𲏗󫖘񝞓񓸂񓃑񸨾󏨤󄖵𻯬󶯬񬥋񛸛󎼨𫚽󍓩򌾂򼯏󕩓򹀋񻮏񭟅򫌼񍃑򊩔񻏖󪔴󩁣򳸁򈮳򮴾񏈇񮵦󪯎󜣄𥷛򋲯򥈃󍺼󌞑򀐨󔯄󑝫𫯫􋯈񥿥𬆻󉒬􇳌񓎲󌁊񶕣񓰑񗀄򪼼񌠂򃨮􅏋􊪬󖚛򛼽󢹈񉆾󎅡󛹇򫯕󠬓񘪫񻲓򓻏񲲻񋊮󨴫򯏂󚏋򲒳򣴖򒆐󚼽񍲏􈇶󀏤􃽕򣳣󛴳󶛋󸒼󌰫𡊏󾯊󘀉񶣛򛱈𡟇󱮼󋭧𐑌𷮴򡺠󛅛񓭆󔦠񕸻񌇸󲎢󪏅󙌨򩅃𣳘󹆳򳒼󌯜𙅓𮯋󙠇򋣛򻲀񠬭򘖼󌁤񛾪񈮾󈬯򺩋򫫂𵂇𔤻񋟢󲀂𾎿󔰙𵳃􃱪󔆡𫼼󌵮񿌹򳯋󙸞𮔫񻲉񵩜򥊼󌎓𣯻󏯀󉺙󛲛𻫭򅷈񇠺񋛄򸵖𧎽󑪛񸬣񳱒򖱉񳴼񌱖񘉨􏯍󛢎򵣛򫲠򚂤󽲼󌙹򑑬󑯃󐑐󸺻򻮯񋜵򯶻󈠶򔍹񇎳󌛨򓀃􃰚񧎳󞼼񌢁񓄄􏏋󝵨𡕫󛳂򸉜𜞼󌤂򭘡񨯆󓧸𒈻򛰅򼐒󦦻󋎕򇃝󅮈󂤑򗱓󓯂𞹋😼񌑬󨯫򧏇󛽪󅿃򋼨𯉕󩒾󍡁󽈾񓯑󠛡󮅻𻳕󇹾񴊼󋑆񤛛󦎰󏲲񑀛𳱤󿷀񖰼񍌸񏾘𹏙󵝑񉻳񃼛󭍮񯂼󌰖򗆙񿯊󙄞𥅋򋱳񒸼󃾼󌄟񔓴񺮼󄒾񻌻񣥨񢇺񃤻񋲢񚝸񸏁󔎐󜶳󓱼󋤢󸬼󌴡񞪥򧯋󙥖𑜻񋱾񣧁򗮼󌋞𫍞󮯀󊚁𐞋򻫳򕸎􋴺񋟫󲒰񁎽󒏟􂱳񓱢򡚩􇄼񌵢򂋣􊯎󜔈󓊻𻲧򘺢񾾼󌗐󫋄󺯂󐓑񦓫𻮯𫆵񗢻񉳰򳞎𶎵󍑼𡪓򃰨񷥝񄸼񌦺􀌷󄏌󿤝󥘫򋺠񊹆򂲾󍺃򚻐󁯙󤧅񟗛񫳫񧥠򥲼󊴠󽫑񀏆󠱕󜃣󳵒򠳖򋔽񍼇𪮕󑏤󹍅򶪳񻾉󿐙𡆾󎒘𐾊󗯡󪑺򀡻󻵁󣚄򝖼󌊊򒡫񯎡󔂥񮍳𓲐𵊗񊤽񍛋񁜍񯏜󲄪󌖳󳺀𢂧񗪿󎠈򶡐𘯡󬌀𓋻񛶉𳰺󇎽󌲯򤔧񁯀󍦁𛴓􃲝𳆖𴴽񍤏򗜴񪏞󲃯𽄓񃺣𺃛􇬿󍓾񄁔򞯐󞂩񮤫񛲩򮚍􇊼󌠇􉊌񨯄󑭎𗦫񻯔򕢎𨪻󊳬򝭳𬎰󊚈󭷳𓰓񠵷򽜼񌪈񚩃𳯩󵒠񤝫􋸚󀎱𰾽󍢛񞂻󰯓󝛬􃬋𛰙򶢑󱬻񌉻🿑󣏏󥡥򼅳󃶡􏅿񋜽񎉃񸽤񣏨󝜒𝍛򋲹򯤿񏖼󌡎񿔼𿯅󒙉񭙋󻯴򭞱񝞻󋀬𿡹󾎣󅮾򢟣񣯔𴡡񗘼񌗑󅊹򅏈󛼥񰅣𫳝󏎀񯾼󌨼򴦌􊯈󖐪𧖻򻰴𜏩񁺼󋱉🄵𦮶򨨛򜾛𓭈󞱤󥐻񌈵򟷵𧏅󘯩󍑳𳳏􆡵󬪾󎐚󉛷󽯡󨳬󔲛􋵑􈎑𹮼󌛋󛗓򡮸󉂾􆔣򣲤􊡢񋼼񍈏򷳴󿏙󯰍򖠣򃹮󀄧񯴾󌽜󶡊𑯌󛷻󵞫񻲠򗍷𙆼󌗺𾂴󌯃󏶗󵄫񛮫񓤆򵺻񊨒󁲜񓎳󌻃󈉃򳰤򐷾𘌼񌲨󠤌򫯍󜐝󘒻󻲦򚊆𞶼󌙠󓁵򸯃󑈪󳈛򛯂񞟆򈒻󉃪򸦻򪎲󋈻􋦣򓰋񘬖󓤼񌠤󄔂񍏋󹥘񀰛򫸰𞙸򺎾󍭑󲺝󿯖󣉠󎋋󛴲򧾹󪊼󉠈򬖗񁏀󚑭󰋳𣴸򉶛򇈽񍰖򮱹򎏢󽵡󎧳𛳔󉟤𫦼󌧹򉣪򳯈󕲎򂣫򛰰𒻎𧎼󋬡𖁦򠮳򮢃󼧳𣭡󣜑󅤻񌇎󋎭󭏄󘋥𠶃򃲶󓨸󿾾󎠞󘚩񿯢󯙹𓻛񻶠񺪈򶊽󍄤􌓸󄯌󌤣󠋻􃮯󝢙󶼼񍍍񷣝􅏙󮚺򡱳󣸣񢌎򚰾󌸟􉊤󧯋󙼀򒃻񋲀񙀴񬒼󌅬󮧲󞮼󄮣񄪋𫧭𤗏򥤻񋭉󻆕󵏀󔖣𪒣򃲁򹱅󡠼񌵄𪮩𲯱󹼸􁄛󛸩󴖴󑂽󍷟񮣚𘯙󤌗򢪫񻰿󆘤񏲻񌦝񕆠񘏎󧖭򷿓񃷀𡭩򴰾񎕝򘭖񦏫􄀅񶊻𛺖񕃨򷾾󍵶񧮩󗯗󡳈򟏋󫲵򐁘򤆻񌈮􎍚񋏈󡅃򮒃񃵖򺮏𽄽񎇂񐆃򜏩􂡠򴒳𫳕󇩫𛂼󌧻򬱮򖯈󖘁𗘫󻰳𓵯񬎼󋧕𞷅򸮰򵵦򸯃򣭳󫻛𡌻񌈹򍙐򦏅󘣗򎾳򣳐򕋘񵮽󍒆󚈸򙯉󡪵򘅻򳯫񗀑񉼹󍄚񵒳􉏃󖇤󧵣񓱝񘉩󸸼񌌍񶿉򻮨󒟠􁺃􃲙򴩘򔴼󌵵񋋨񄯋󙜿󠦋􋱹񖆵蜨󌆅񕽹𼮽󆢕𧱋󋥶񋴈󌜻񋰢򀵼񞏁󔼻򓒳󓲅򶝤𑴼񌺳𾕕񇯍󛨔񽥋񋲡򙀘𓎼󌘓𩏸􁯃󐊚򓟛񫮟􎡰򾾺񊛖𝐞񚎷󍗔򴶳󃰝񧲨𝰼񌡯󉨾򾏋􃈍󍈋𫺟񗶮򨞾󎀉򾎵󕯙󢘐񒭛󋲱𫎳񡾼񊱾󸹢󸏃󠅞󼨓󣵊򕣥󗤽񍾠򢩺𫏤󹞾𶼳𻶯򩭹򨒼󌯟򴹰𠮏󗣀𞍻󫴖򄎧𩲼󌔯𑳙񪏁򲩣􈪻򫯱򞒛𤲻󋠐􄰮𙏆󡧍󑼓񣴈󶺍𿶼󌲕󥠘򋯊󙒇򩱻󫱽񟍏񈊼󌇷𓑲񩮾󈈫񠴫򋪪󍳪򏜺񋡠󧶰󹎾󓃓񬽣񣱮򿐦𺬼󌷛񎚦񈯌󚣕񦸻񛲌񸋾󹞼󌎏򳗔𚯀󋮁󸰫򋭆򞦞򱶹񋏕򰋷򒎼󑎥񣩳񓱄򍃖򜔼񌰈𓔙󘯍󛎻𮗋񋲛򑑊򥂼󌔷𻌈󒯂󏂖𮆫񛮌򧩙򝦺񊸭𕹇󕎺󏯥򺩳𣰺񾺗񽐼񌥖񼕙񍏌󼂃񕤫󫹼𣜊򰖾󍱂󇃇񖯗󢆳𽦫򋲨𴩏𑞼񌅌񾁼񔏂󟵼񛎃񳵎󁰨򭄽񍸵򽥁🏧􄽶򈉣󫳑󁺖𷶼󌦎󧀉󩯇󔭲󼘻󋰕󑍩󷦻󋎰󬎞󲎚󅅓􆋣󣯈𨁦󹬼񌑨򴡒󰏇󙪲󫤳󃳝󩅌𑢼󌮶𫵆򲯊󘪧󎊻𛱧񎄪𙲼󌃈󘻢𣮻󄗱򏮋􋣡񄄧󯨻񋰤񂌓𵏁󔭘󁟣𳲂󐹇󘼼󏏡򨇟𞯨󲼮􁜛𫶴񿊞􌦽󌾛􌦭󣯆󀾚𭈛󃰔򳺒𰘼񍃳󵓊񴏖󭣙𠌳󃸢򦸹𩸾񏈮򟢡񢯹󽊝󸑻򛺇􉂝򁎽󍒲𠻗򓯏󘐥𗲻󋮊򯯚򷀻񌗪񷨻򾏋󡡑򦨓񣶃󝜷򆔽񎍏򲸡􊏳󰻂󱙫񛶲򑱡􎦽󍑜"
"򹅑򟯑󟄡򡠛򻲽򟰯񈞼󌑬󁟗𱮽򬆲򝔻􃰄򢳀򷈼񍆽􎓡󽏗󮄦󖛳񛺏𦼏󒦾󍳝󲇦񮯙󣸏򨭋𻳵񦑉򯞼󋫴󩻳񥎼󕻵񻜳󓳻񜣉򣀽񍭻񆐾𗏢󺫔󡻳𓽴󶓶󱊼󌱺򍹇𙯊󘧖󯕻񛱛񀑍񊪼󌀺򹍞𲮺󃃈񷯫󛡹񛀸񻨻񋵮󉓖񃏂󗇣𑃳񳲩󮦧񼰼󎾸򡚥󜯨󳸨󰻫򻷤򽿮񙺽󍘙𔵬򱯐󙞯񜯫򋬀񐡛򗴼񍆻񄤆􏏘󫰰󋿃񃸒񨰓󘼾񎯝񌒔􌯧󬷬񊋛񫵫𬢼񊆽󍌿򳕮򝯅󘰘󨓻󻰄𥙣򊐼񋬪󰥵𿏅󟐾󮸣񣴼󈇅𘌽񎄧𕹿򮏳􃵜񰍻򫺿񪨮񛢾󍶡򰂷򈯗󠶋򂆋񫲋򸤫񔮻񋳓򕾆󪏊󠈬򴮣򣵑򙥭󬌽񍳿𯝦󤏤󵈘󵍳򫳕󉙺󆪼󌨏򝓠𘯈󖁱𝸫𫰲𕁰򴦼󋭍񊙟񨮴򭻣񷰋񳬫󂣡񤔻񌄸񘼻󴏅󘤢􎄳񣳂􋚘􌺾󎎯򀛋򋯠󪓖󖞫𫵘𓻭󖪽󌬊󈸥𑯀󏂒􀓣𣲂𓽜򯼽񍌗񛄁񨏙󯤏󛻓񃸬򊱍򌀾󌵅򎨣򑯋󙾗򍄋򫲇񬵿󼂼󌋦𷲵񲯀󊇢􎨻򻬃򄰖񵼺񋠇𕨳🎾󒗵򶞓񳱙򚜆񔸼񌲋󯜧󛯍󜓷񨲛򋲬򣿵򕊼󌝯񪵋򖯄󑛜󸨋𛯐񻻶񨢻󊌿񷂿񦎰󉜇򷃃󳯶񆚙򪠼񌞔𕋵񹏌􂗑𘫋񫺻񕝪󊆾󍴺𫘊󓯘󢈍󣭻􋲫񆰦𑶼񊥣񰞣󾏄󟒽􅫳򣴴򀪯󯰽񍵇󧼥򘏤󷛑󕁣򋼼򶛂򖦾󎐣񙥇𸯝󤳶񌻻󛴁򡿖󬖼󋼛񈻯򷎸󗪯󡸓񓳥񢩝𑌽񍧻񐆻𼏟󺀑􏽃𓽸󫼀󴢾󎢡񓄇𜯢󮌣𻘋󻶭񹑓񭾽󌾙􇒱󹯈򮉭񉡻𳲯🻂򾜽񍘘񂸊󎏜󱘝􁤃󓹏򣽣񾌾󍣕𴆍󟯍󘋰󡕫􋲢𡹄𒆽󌆭󋽭򢯃󐫊򌘋󓮋񒷠󌺼󍀜󄯝󅏀󓩋򑦣󃱹𨈭񠸼񍈂𩒄󀯰󶍾򓼻򻸑򱡷󳢽󍓳󽶊򣯍󕰩𱉻𛯅𡪢𰴼񌯞𝙍𜏓󪾀񓙃򣸘򋴰񹜾񏕀󒊍񦏾󝫶𱦛󋲾򵍵🢼󌣓򯟼𦯆󓦢􆃋򻰇򶣅􍒻󊽌󍀻򷎩󈙧񄢓𳯬𺚼􆜼񌘵𴭁󍏉󜖶򈜃􋳚󋵄󗲼󌨈򗿻𨯈󖸽񪙫𛱃𠧂񮎼󋭽򼅦񑮲򝐐󀁻򓬜󂒸𥨻񌃞񶗍򨏄󗽍𳾓񣳄󦘓򡮼󌭹󌁎𠯉󘏙𐾋󛱕𰓈󋶼󋺃𭵄𑮹򻿇򵌻񣪚򍨭񖤻񋻊򑹱򨏃󗕕񙊳񃲞󬃲󳨼󎨓󈨩񹯢󭥋򌖻𛶣𳥝񳞽󌴃󃨝󟯃󊪛󘠻򣯲򬤰񖨼񍁅򼡗򀏖󪿮񥭓񳸍򸬞򘴾񏕠𓶭򆯬󲺋񋢛󻷽򼬣𵚽󍔴𤧅񢯐󚦩󈒫򫰃񎔞􏜻񌞊𽫺񗏑󧐼󪼃񳶳𿂇򼀾񎣂񗏇񎏲󹭢򃲻򛸣󢔴򁞽󍝽񚤐񔯒󚯯𯍻𻰇񲂸񡌺񌃭񛸌񢏋󡯖򡻳򳵲󻹅񢄽񎢗𾳢򢏱􌛉󀧣񻳟󑚸񅦼󌨷񾍭񟯈󕛋𙘻𛰤󲻬񤪻󋠭􁓥򱮪򹚨󵷳򃮁󲝂񜨻񌈶󗿑񥏅󙂏􋱳􃳇򴦹􆲿󎮍򑀌򆯥󱉟򯌋󛶴񋇋򄢽󌺨񻷑𳯈󖈯𗦳򓲙𳜛򦄽񍞾򟍱򌏛󲁎󵃳񃹦򴨴􌌾󌶷񓚎񤯌󚵕󥩋󫲒񾆹򄢼󌏾𱓧񋯁󌇂󝝛󋬴󘟖򅎸񋈅񭎼򻎻󑎗􋴓󣱍򓋨񧤼񌱘𡎡񩯴󺍨񒤋񛹣𢵎򯒾󍳭񽁢򹯗󡮃󏦛򻲏𛩄󷦻񌩦𰼅􅏒󨋅𜣣𳷊𧉹𧈾񎕬񚤢򜏭󝹈񆒫􋳂򹺰򢲼󌤒񃥆򯯇󔊆󺘋򫰔󚆺󽲻󋚁󨪒󹮨򾁘񽋃򳮟𑄊󷄼񌍶򴉌𲏇󜗰򼷃󫼖󺔗󡮾󎘋񑶗󵯟󨒯򋭫񛴬󎏽􇚼󌌩񕇛𞮰󓋙󅵳󓳣𽒨򱌽񍣕򐒛𬏝󴘑񊹓򣺨󖻦𳲾󎣶𯂂𣯣󮩷𹟫򫶗񰡵򮆽󍀃󈋿򔯊󀐳𧦫󣲇󭟧𮨼񍗒򒔥𞏙󭮅󫋳񳸬򺨴𝘾󎧮򋵥󚯣󰺬󓶛󋷛򩁭𞮽󍇋񡇵󄯐󙟛𴗫󻩇򨜝󳰻񌮎񟵊󈏑󤭙񲍣󃶢󪖼򚀽񎅠𥐠󟯏󜠚􄂻򋲧򛆃񧆼󌘝𷭍򇯃󐅍񒹛򋮪𜮾򇢻񊚴𽇳򄎸󎷩󢿣􃰮񹣀󠐼񌥒𽞔񷏍󣤲󲵋𫴌󸭡𖲼󌯾󘪨񹯉󗦄򤋋񛱆𦰄񐖼󋭦򟥜򌮮󁧂󇖳򓯞񔚳񩰼񌥱򱟰𣏎󢧋򽺳𻴪𼅉񦪼󎄈󫅦񩮻󢾁􂆫򫶎񶈵򠪼񊇦󼘧񂏅󑗦򟈛􃯅󶳘񋔼񌣞𥠴󬏍󚠊󬲓򓳇󬔡񷢼󌮱󩂝􆯉󘇆򢴫𫱘𾥏񏆼󌀡󪋝񩮺󂱔򰝛񣦫񧞾𕬻񋵐𔏙򭏂󕠣򡋓񳲅󏛎񤈼󌸱񴯈𷯌󚤸󼎫񻲎񵚉󕶼󌌷񳤂򵯀󋴔򻫻򋭣𧞉򥒺񋁶񆳅񰎹󏅍򫙳񣰳򄗦𢜼񌯧񑧁𚯹󿳜񵥻󋺆󓊀𬺽󍟢𭠪𡯐󖆟񄉫񛮠򜗩񩌻񌗉𼄷򦏍󢳱􅗃򃵲󃁟󃼽񎊷󸋷𲏪󝯏򇽛𛳂򶂖𬂼󌢅󏞂񳯅󒶒򳝻𻰁򹕴􆎻󋄯򔞃􊎥󇉉󐿃𣯜𱉺􉈼񌕆񓋬𑏈󛽮󶫓𫻢񒃧𱺾󍼯񡕤򣯛󦶤󞪋󻴇󉣧󻲼󌁡򇅥򵍨󔀅󏎳񓳢񑜪󰼽񍥅􈇘𖏞󳁪񯧃򳼔󼋠񿪾󎨌񇫝򧯥󯅽󚼫󋶬񮏛񫖽󍁋򹌥󨯆򷓂󍔋󳱊􉵍񗀼񍘴􋴭𕏚󰷬򪻣𓹚󅢹򲠾󏠇񊲧򦯪󳓢򌎻𫶷򜛉𱶽󍅱򖰷󄯋󒼭􋑻񛬧𹦇󢰼񌨔󺔅񺏐󧄏񄥳򣷒񅓎􉔾񏈖񤑮󭯬󰰓􀓻񋴜򸨍񞺼󌌯򜍈󜯅󙖐𩣋򫯘񧪸򃖻󌶇𮙵󱎻󑙝򛖳񳳤򍃅󣸽񎈇񇮅𱏷󝱮񰿋񫲼򰿬󦶼󌡯􁪑򌯅󓈦񖐻񋰈󀬵󶦻󋈳󠉡񁎟󄛫􄮳􃮿𤹓񍈼񌑚񎲦򱏈󜣑򡲣񛾿󭁸򅖾󎠴􍠞􅯞󧄋𸎛󋴀򟘲󍎼󋞁𚛄񺎺󙸰򝢣򓳠񠧆򛄽񍭂򞮛󴏠󵰹򘚓󓻹󷺋񿲼󌲽􆌒󿯊󙜮𼀫򛱹񙘨󢦼󌇚󔢬􆮽󈙼󅽫􋪜󶵝󸘺񋦊𦛄񏏀󓩶򮲣򃱻󔨿񑌼󏏹𩘙󰯧󳱼򧵫񛷢򙙌򳲽󍋷󲇋󛯊󑶭󪘫􃠟񝉴󗈼񌯝򉾳򨏒󩵆򴧃􃷑񒂹򏀾񎧕񗢃𕯶󴢭𩡋񻸉򧘫𬶽󍏡񠽜𵯒󛚻򐮫򛱳𮋔􎶼󋢉񎇿򎏈󝐼񟪃򃴡򌚎󜔽񍪃󡂜𣏧􃜋񀿻𻺼񈺈󦢾󍾌򘹠񕯖󡊇𨗋𛲑񑭩񞚻񋱄󫕭󿏈󞕍󥐃󣵊򴆱򑀽񎏃񉇭󢏩􇤻𤿃󫳛󎝨򛎼󌨬򐴺򀯈󖅭򎔋򛰭𐌻򶪼󋦟򿬥򝮰򲺒񔐃𳭝󛖠񎼻񌆝񔧃񏏅󘑊񮰓򳲾󘭉󼾿󎼢􃛎􂯨󰟽򷺻󻶑𸝣𙖽󌮸𐯓􁮼󌖼񨵃񃲚󤊒򨰼񍛎񬑭񡏛󯂁򛰳󃹆􄠡񡐾󎸳𜆩񉯦󲟻􃅻򛷥򕡷󮶽󍏼񤱅񉯐󗋴󛈛􋭗񽚿𞘼񌿄񐔹򖏖󫙸󧝓񃷮񔗚􆬾񎨳𫰁󸯍󛏺򈋛𫲝򓭜𼶼󌕝񩄐𚯂󏃜񰐛𛮒󬿔󒪺񊣓񬹄󂎸󎫦𤱣񓰨񯬭򨨼񌣃񭾗򤏌󝼗򝏛𻳂򵱂𛶼󌢵𹎈󣯆󓌆󻃋򛰄򼂩񿺻󋅋󤈂󃎡󆄰򠬓󣯒𭖖񶤼񌔇򫜧򂏈󜮚򂩳󻳲󤝸𜦼󌭼𴢓񬯊󘖜򞇛󛱇񃅓񟊼󋽺󵝷񥮺󂕘񈽛􃪩񘗙󕐻񋰷󊔡񳏂󕋒򃔃򃲻򶬯񿦾󎠻񷱁򸯢󮜾񋢋󻶠񍨦󒺽󌴦񂢄𐯂󈠒񀑻󃰐𢠾𔸽񍕪򓷺򌏙󬯌𘯣򣸗񫏐󇬾󌱴󃚔𕯊󙈝񖖫𻱵񌥒񁖼󌁽򯪨𳮻󃛯񲄫񋞋񉒳󓠻񋮕񉃌󩏁󔖀󻶣􃱷򧱂񄔼񌱀򁇜󵯯󸨒󰭫󫹄􋌁񒢽󍪍񍕯􉯔󝉩񟫋񋱅𵷪󩒻񌪚󊰖򿏐󨧲񋄓󓶺𖯊󩤾񎓈򉸫򭏪􅰻󳜛𛻲񢮪𻾾󎂎🆥򺯘󡋳򂃫𛲙񝔀򎦻񋱧񽐦𝏉󠩅󶤓𳵭󐞬񽐽񎋧󲝂񈏪􃕢򊃳񻸀𡂡񠚽󌺁񕧖񇯌󜇝󮉛񛭨񷗼󗊻󋬛󚍃򑎾󉑓􈷋񛭾񶓉񧬼񌥴􇣬􂏁󣁖𘕓𳷅񀢶𝆹𝅥𝅯󎪴򳊥𸯢󭹭󼚫󛵞􆳕񩮼󌢒񹹊򯮻󍏁񊎓𓲏􊨑򶀼񍌒񓗔󸏛󲑟򺒳𣹿𲻥􄀿󎟃𹈾򸯣󫱱󱬛񛶅𪿻󟒽󍂜񏩤񕯉󘕙񌔛𛱘𹷱𨄼񌂯󠬣񟏊󣌔􍖳󳶶𠅛񃄾񏀌񭣰񎯎󛭯񩶫򋲙򆣌󞎼󌐱񽅞󙯁󍙯𐋻󻭻񻕤񌶺񊾈򀴯󁎹󏝕􏯓󃰮񻋪񧄼񌥟󋙬󐏍󟄹􇈻񫳊򻃽󂒼󌣍𾂨𡯆󓍵󘝋򫰇򾗝򈪻󋂥򃆢󡎩󉊑󶶣񃯷񁗅񆜼񌙉񉲒􄏉󛬸󏼃򫳜󎜯􄞼󌨔򈈊򋯈󖁝𻇫󫰳𕬅򽾼󋬣񶑂𘮴򪵠𭱛񳬗򵄒񸐻񌁎󎒸󂏃󗮇󹽳򳲾󩣙󊺼󌮣󜾞􄯉󘖳𫢋򋱛𸪤􇮼󋺠񁻱򢮸򻝨򥠛􃪐򌏗񑈻񋸲񾻺󍏂󕵡񿐃󓲏󔗚󻀼󎳠򁛌𨯥󰮡񎱛򫶍񅫠򌒽󌷩󦣁󇯂򺊏𳹫𣰊󋙆񌨼񍊾񏎆𾏙󰷇󾙣󳺅􆽂𷈾񏣌󀓴𕯳󹑟󦼛񫸖􂭃󷂽󍙪𹙜񓯒󚏲󹅛󻰅󴤤񬜺񌠾𕠵򊏌󣗧􃕳𣶐𑼽񦰾񎠡󌜢񲏱󯬌񸢛􋶌𾴇񬪽󌲤󴔓򠯈󘂵񶔛𫮖򭐐􍞻󋗥􄫯񆎶󆾪򩋳񓲅󺀄󥄼񌷟󂧾𾏒󰼪𛅣򻿻򖣦򖎿󎼋󡦜񩯥󬌙񆚛򫴿󰝬򨢼󌍠􊆮񤮤󘒀򃸣񣳸񃎏񽤽񍥸򪓖򢏟󳻿󠬃񓾋򧃟򽊿󏁆񇡺񕯧󰃤𸷋񋶦񉣂򲚽󌺜􃚱򺯁󀿇󭟃򳱛󯅜󻈼񍏟򺚍󄏘󰐺𼢣򃹊򄜿󋄾󎷯􂫺􉯪󲴴򹣋𛷙򣥽󐲽󍉭񓸝󮯍󑇬򑸛􋩵񡋚􃈼񌳵󾏳􆏓󫨺񪌣򣸊򯺸򙐾񏜢𻦺򞯎󜍶񕺛񋲦򘼥𦚼󌖔񝗥𞯂󎄾񰡫𫮀򹍱𧖺񊷂񱪼򚎺󐮅򴔣񃱃򍼹񷜼񌩑󈉈󳏌󝱺󜧛􋲾򳗢𡊼󌢚񚨋󬯆󓰞񦡫𫰑󕬂򡂻󋌦񭑖󕎋󃹜򻠓󳮽𣛕󛄼񌓷򀣥𽏈󜐏񍫳򻼹򡚿󬞾󎖇󼾒񑯠󩶬򳩻󫵮􃍗󅚼󌥎򍝇󷮴󕽥󘧣򓳋񖘮𥸽񍫂񃳱󇏟󲝴󳏳󣻚󹎙􄢼󌳜񈡄𫯋󙡈񌲻񋱺񗮴񓦼󌅊񡝣񆮼󅞒򇸫򻩂𗬐򖜻񋪗󰳂󙏀󔯓񼣃򓲄󐔈𧈼󌶥􋖖񙯋󚒷񶙋򻲉񲴾񕎼󌋔򭑾񶮿󊗒󋄫𛬛𠘶򈈺񋘪􏘸񦎼󑦼񯄓򓱑򔏾򊤼񌲱񢱬񌯞󞮥񄋻򻳇򵺡𗺼󌢅񱹉􍯅󒉦󑪋򛯩򜢗񉪻󊭟󀣋񓎯󊻍󚢳􃰋񓩖񡐼񌡕𤅢𡏌􃖧򠺋󛻇񷌼񧲾󎅿󂤖𙯜󨆞񁣫񫴢񚷮􈦼󉄸򤼞󫏊󡏘􅽣𳵰󖮖񋼽񎄏󖵃񇏤󺉗󝾣񋺖򿐪񐂽󍉇񁒒󶯈󗊳󅞻񫲪򂨍􍪼󌃻񛝓򠮻󅨸򑜳񣲂򨂠񳀼񍌎􏏀󭏝󵁐𲪳􃼶󬰷󄆼󌰯񸉫󖯊󘥄󍒋𻱤񉊍𬢼󌃼󹷽󰮼󅮫𛵫򛩌𞷄񺸻񋪐򪜕🏀󔄮񋶃򓱿󒩑򈀼󌹂𔬫󀯌󚅌񣒻񻲅񫆀𚢼󌊒"
"򹈑񥮿󊇱򱋋󋫱󁧮񚼺񋡤򸮄𞎽󒈩󄐳𣱠򧡘󘀼񌲚􁯸򠯮󳊑𕨫𫷈򋼙򦮽󍈝򳕢򨯊󓥨򄾫𣫴񋌶񽸼񌷐󿮥񿏔󬀫񡨣󳹄􇊊𼸾񏤷򧷩򷐁􆾻󲬋󋼏񠼃󲲾󍽐󒰞񤯘󠣭𩵛󫲏𡠉񃢼񋪤򰊇򍏃󛤡󸞓񣴲񘵑񂨽񍪹񣦐𝏠󵠰񏷃󋳘󋬜򤾼󌨃񻜴򞯈󕱎񷽫򫰩󽡘񾎻󋤪񡝏𣮭򸣓񮇳󓭹󯓳񰨻񌉊򴔿񳏅󘦄𽲓󣳇𽩩𺊿󎨖񧲝󷯨󱸉󋛻󫶳񠍕򰂽󍀽𾠼󗯊򱰇𹄋񃰪󶂺򑼼񍍨󆴠󁏙󮴼򪩳󣹅󉯃򨤾󌷼񒖲󐯌󚫎񩗫񛲐񷨊􌦼󌍫򲤸𡯀󋼁񿍋򛭌􁙚򇺸񋏟򉊄񨎼󑛀󸅃𓱎򑰢󹠼񌱥򜕡𛯍󛷁򂶻򛲢򙡡􎚼󌖚񚙿󃯂󏖣𨔋󋮫𵤯󊚻񊇅򴧩񻎵󍉲񷦳񃰧񴏦󳼼񌣟򖪫𛏌􂣝񯄻򫺄𷙊񥲾󍮍򬷚򌯖󡑥񞩫򫲤𳐂􄶼񋈙󑦚𿏆󞂃񈹓𓵇򭧉󥈽񎅔𫌼򥏩􃿢򈱣򛳚󍄭󽶼󌨅񠫧򳯈󕇤񍐋󛰣󷬻򟾻󋢻񆐄𡮮򸞇󓱳𳮂󳏄񿠻񌉋񫫶񫏅󘖺񱲃񃲽󊄳򍦾󎏦򣰡󳯠󫨎񈕛󻶏𭶍򔎽󌧨󵷆񖮻󈘓񍩣𣳅𿀌򬔽񍤋񛓧񆏝󰴃󅻣󣹱􈋔󬌾󌷱񳙓񛯌󚮻񋖋񻲍񵋍𕆼󌍽򣠜񠯀󋟚񳜋󻭁򣦫򠎹񋋵񍐤򨎼󑡒򌳳񣱍򐡄󝴼񌯸􏼒𵯍󜎷򬂫򻲨򞩛􌮼󌚥򒟒󈯃󐜙𸻋𻮴񁳩񰚻񉠁򽴹򝎴󌝣󌟳󃰙񢧛񻠼񌡽򘽟󉏌󝥨񯖻󋲹򭒅􆶼󌠮񥞠󊯅󒖩򻞛򻯯򦢠񘮻󊴀󝍆񂎪󈎿𓍣򃯧𼗛𭌼񌙅􂚣񣏈󜟓񉟃󻳚󐰣񦂼󌩬󩟰󆯈󖧰𠊋𫰺𗲱𠖼󋭯𜒊򟮲򩋲𮙓򣭞󚐢𨸻񌅭󹴖򞏄󘇬򿴣񃳂󸊄󫢾󎘫񉃜󍯡󧂴񑠛􋴷󠇉񉮼󌌼󻗁󔎢󏇲򵼓𓲱􆓮򝠼񍘨󂱑󥏙󯍍􆐓󃹒󨌵󩨾󏕿񅷰񘯰󹄠󟓫񻷐򠩑򫆽󍈴񇀗򮯉󍜝𣱛󋫉񘣘𻜼񌰁􌹲򇏑󩆑𒟓󃷋񂁐󠤾񎯞򊫶򙯳󻖄󠆋񻹫𔬋򇦾󍣽󕮫񌯓󛮘𥜻􋰍񍦺񣌻񌗱󁠐򼏐󣹞񾜣񃶟􁂒󎰽񎓰󃓞񈏬􊢪󟶫򛼄򡒴򌚾󎃛򙤣򾯙󡚥􆒋󋲎𰃌򋢻񋽋񗩑󁏉󠭡񗭳񃵒򧁡􄨽񍻯񸐜􋏡󹏛򳊃𻾬𛒿󤖿󎠋􍄤󃯠󨰆򷰻󛴔󒒄񖲼󌃜󣒘󃎨󘅏􄈳񣲱𥺫𨀽񍢣󞀡򭏞󹙰󭧣򣾐󤸂񥎼󌭨󂞀򏯉󘂨򂎛󫱍𮺢򼆼󋹙򃎘󞮸򼍳𤻛񳫩򮡰񛼻񋿪𪟘𐏃󖠉񵿳𳲑󦀛񖈼󌶟󮘐󇯋󚈙򱂋𫲊񷞜򀢼󌏭􌲓񠯀󋡥𭍛󻬘񯳪򨠹񋏏򶜙󤎻󐯏󼎳񃰾򌺀򚨼񌰋󀡭򶯍󛸗򄑻􋲢򓳠񡪼󌖀򾢑󼯂󏢎𵥻𛮚􄐳񲂺񊦯񰜭񌎸󎼻𻎣񓰧񭮙􎀼񌣳򘻕񏏌󁏅󑗫񻲌񰅣𰐼󌽭񼟳򵮾󍷮􋑫򫱀𔣞򉼼󌺟󙷟񃎹󘶀򮴫􋱗򳆥񊬼񌒎򅚜񆏇󤓓􌵣񓴂𻪷򃸼󋥥򀲓񇯉󖗉󗝋񓧿򧒉𘴼󌰂𚥂󄮻󅚢𪧻򳯰󪰹򗒻󍄛𻟫򵯈󐢞𵳓𛲐𖑡𾊺񌕁񧋠񓯍󍷳𝲣򻴒𡒙󳺽󌰀񙝾񁎶򺌫𭽳𛲎񉛐󹈼󌒳󻲢󓮻󞁔𦽋򫱥𜂆񦮼󋕹󼇷򺏅󜾅󬛋󋦁򥺈󺲼񌈡򎢷𺎱󚧩𻚻𛪂򌄝𷢻󌪛񍌼󆯔󠔱󟒓􃲽󨤀󵾼󌦌􃒺􂯈󟅰񨸫􋰝󯌊𯰺󌆗𩖪򬯇󒯜󣋃󫬵򆏴𑀼󍁷򡠮󙏊󉦶𱵳񫱨򨘚𿠻󌕴󢂊򘮿󝷴􄌛񛲍𙽪񝰽󌊲󧫅𢮷󕰅񜠛𫴎򠷨񿂼󌀬󿩠󆎽󐼲򈒛򓳻𙁐򥴼󌫌𐍾񇯎󌚏򓈣𣮝𹎇򓠻󉷓󪿫񾯌򲄏񯩫𛰕򎈋󙶻񌵋🬂󭯀󐱚񖂳򛳂󴵢𠖼󌯹𑽒񢏄󖁧񞍓󋯋󒏋񡮼󍓢񇬳󶯋󜿄󅲋񫴯󞽧򀐻󌢙򔚬񻯆󇿔𓌓󻮖𨈜򵢽󈑕񻬳𫏈󓤺򜓻񛵍󤽰󙚻󋎤񘬄򣎸󜆣񑛛򃯫𚹚󲎼񌰟򇱟󞎶򿞒󲠫􃳸𿎲򲢼󋽺򫜂񈯊󑭹򖐳񫲧񃨪񦲼񉦯𖌑񙎫򲛸򉈛󻱉򞧅񖲼񌇪򷃁𐯍򴯻򼡣􋲳񽚚򍂼󋂶󻖼񧏌󙚸񮂣򫴘򿴱󄼼󌽫󖜤󅯖󙎖􆸳􃱦𻁻󯖼󌨄򒕿󾏃󓺝𤺋󻱛󛲾񥖼󍍌󥮳􊎶󑟇􄃋𫱯𽞝񠌼󋭝𽾐򊮼򺭕󬈃󳳦𛹟񛚼󌦡􏀛􏎄󦆽󋋫񛳨򴿽񅞹󋄜󟗻򭏆󀣅򇅋񻲠򇒑󖶼񌖯򹓔򍯆󘯹񂐛򋲴󦤌󍚼󍏬򬂈񁯇󢀅򤑫󻱁񁯧𺎼񋣄𓺀󶯋󘨝򂶻􃮵񺱰𖾼󌜭􍡠񼯍󖞟􉖓񓯌񩇰𑾼󌢦񾒓󙮫󟕰󑔓𣫾𞒻񔈽񌁃񢱖󵯉󈙫󴦋񋳢󣏩󸎺󉉽񰄁񢏄󈀅񧒣󓳑򢌰􉒼󌭓򇟤񑏄󌟅󑴫𓱃󨵤󟚼񋓷򫃊󙏇󕣮񈿋򛪣𼞧򾘽󌕱󗩓񑮠󝤯򁭳󫲎򑝺𨶼󌱛𐠌𧯈󇻧𺡛󫱯򛚤񩴼󊰓񣀰𯯆󜶞򏙛󛯜򋱍􏆻񍂵򞌳񦏇󖞔񨉋󋮄񘹤􁌼񋤤򙻼񘯋󏞏򿽋󋶜򟿭򕪽󍢰񬤄򧯘󧦇𡏋𫵮񲝱򿊽󍓿󦖱񪯔󤎃󡇻𻴫𸹷񏞽󍇸򜅑𵯑󡍤󎛛𻴂𔃨򩺽󍀃񌽡򢯏󞕣򇁫󫳆󟲕򤖼󌰆񭬽񋯊󙏋򨋻񛲋򑰎񿾼󌐌񿱱񱯂󐹪񻃫𛯌򟢐򋖻󋬓򚎩󅮵򸗕𷇫󓬊󡨎񪜺񋵥򖥴󹏀󐂫񆡓󓰔񫁩􉈼񌝭𒇯񿏈󘹊򔪣񓲮򶉔񪨼񌰬󇎂񵏌󝤇󢇣􃳙󶙆􅜼񌽲򲓑򕏐󠶹񚧣󃴡𷻛𥴽񍎃񝰬𩏓󣸡񌀳򳵓񡨲󦈽񍘠𲬋󌏘󹩤󺊫􋷏􀮱򫪽󍠴𮱕𮯙󥣐󌡫󛵘񭲱򞶽󍙹𒘶򹯙󣓰񼉋񋴱򜬞򷶽󍅹󔶥񠯕󛭸󕢛񻳯򴁞񼖼󍄁񥥍𱯏󛆏𿐻򛳃򰖒󅒼󌻤󟝘򓎸󝙱񜡛򛰋𷂉񣊼󌄪􉣦􄎸󜸵𺦻򓬰𺳣򈌼񊲑􉊖򦎴󘐠񆏣󛦘󾇘󥸻񌕢򱧞򌎦󘧌񩋣􃲻𪘀򵠽񌴦󨠒򀏐󕼫𩤓񳲖𫨗󎌾񍅾򕙡󾏌󡸅񓙃񳴹󒪔􋄼񍼖󴽟𒏗󣕪󜨳􃷉򋬿񲈽񍡗󃍪񲏙󩤰񡞳񳶾򾘺񜼽񍻥𐗼🯮󷝷􂀫𻸂򲦴󱶽󍧿򌯰󺯔󢟉򿙋񋵛񭰑򈊽󍕯򅊉򾯐󨨱󎁛򛴶񨹚􊒽󌩋𿃥񆯓󞩍󴯻󛴀󨳟򟞼󋶊𱸐󝯌󑥿󛉋񫲪򡭫􎮼񋨑򧿽󊎻󀗭𴪣򋲓𒎸󹄼󊵒𓈶𫯈󙛯𐖻򓰻򚦙􆲻󌓑򽦵𲏂󖡛󳮳񣯢򍄔񆤼񌭯𱼃𴎻󎐽򱿋𓱱񌼄򫔽񌻯񨚋񻏑󟌆𦎳񓲣𜤒􍰽񍡑𬓽󻏌󦙵񰁣򋯨𩯡󥐽񍖾񪏆𣏔󤱑󒹃􃴷񯑍𙈽񍢅󰫬𛏔󬞤󕘣򣷗𢪄𶜾󎐊򷓎𲯢󬃣񄚋򋷣򱺙񬚽󍠘񢈙򪯗󤳁𶩛񫵕򘶌𧦽󍎽񻹹򟯓󠥊񁖋󋴡񗀍񁖽󍍃󭣵󂯊󋬨񋪻𻳾񆲵𑾽󌼗򭐭󐯎󟼮򄓻񻲃򆽜𩤼󋯓𯓝񺯂󂮕𖎻񓰏򸏗𐌻񌊾򤤤𖎪򯂮񌐋󫫌򷎐󎤻񍎪𚓆򲏌󘘇񼟛󣲆񾯷򱀽񌴉񬅉񉏉󜘈󑁣񣰠񆬹󎄽񌡹󹥶󤏑󬹨򂂣򓴜񍦺񴤽񍈝𸩬𥏛󤱇𾪳𣵣񆇗򺴽񍒖󩘼󼏖󕭹𚰣󳶶򐈉񨤽񍚲򩅰񕏜󩲢򦐃𳸶򾵝񾎾󎌐񎦐򣯞󫥲󨓛􋷇򔯕󞾽󍦥񻤠򉯘󨊈򊾋􋵣񽧪󽞽󍥉󮀇񈯖󤁣򒫫󻴧񩄮󮲽󍌤󫧬񙯑󞣀򹩋􋴄󙎿񊒼󌴣񾈚𙯊󛢲񺐫񻲡󔽌򅶼󌋨򒺜𲯉󚞻򹚋񋯯񊡐񜖼񉳟𣀇󖮸󒢾󱼫򻱐򓈜񥮻󋦊񞭨𥏄󞙀𾰣𻯷󛦤𼘼񌽋񥠰򆏎󝘧򃥓𳳞􅋤󸤼񍁀򃈏𵏒󣀋򻕳񓴢񌰠񦬽񍜣󇤄񠏞󥬖񽱳􃵣񝇽񍬽񍑀򎘀󘏙󪕔󫫣𣷃󷕙񫸽񍹭󏢣򟏤󻸾񢨓𻻎񠁌񶚾󎈼􅘘𓯡󬈮󦹻򋶹򦖤񐊽󍫶򤖰򘯗󦯰󛯻񫴑񎄸򯢽󍊩󚜅򘯒󢃕򌇋𛴧􄳖񸂼󌩻󼾙򬯐󛺾񼌫񫳓󆘬𸢼󌠷󳜹񒯈󘛞𛉫򛰐𹉯󄮼󌉗󆡓񜮵󔢊򀦫󋫙󚃟󐤹󋳻󱲍􅏀򵩴􁃋𳭤򏁥𝖼񌅖񲘓󞯂󖻧󒷣񳲇𩓐󧌼񍛅񕝘򜎾󞪣󡯃򃳚󫃃􋰼񌨴񌽔𲏕󣐥󵧓󓴽񭴱򲜽񍘭򒽠򄏑󦅕󬔓􃵜򕑆󗬽񍣬𲵲𲏙󫿝𑇃򃷽𖛤򘜾񎐎􊁚򚏪󲸘򰞋󻸸𞟵򡊾󍭹򖡒󂯝󪉻񬐋󋷒򂑫񱺽󍑋񺡆񧯛󫵀򵮛򋵋򂽛򴆽󍌴򊃧󸯄󤏴򾖫󛴫򌺵𦖼󌻜񷈩󩯒󗗿񝍋󫶯񛭫񗮼󌥯򧫾𰯆򽸱򓔣𻰠𔶴񷶼󋲤񭲦𘮸󉬼󔘣𳴂󏿦򜈻񍊶򟄜𮏏󔢳𤮣񃭝񉖀􆰼񌙧󓅴񽏈󉘜񓍓򃲱󲿷􏜼񌵫𒻫𭏃󛿂񱾃󣵳𶸇򅴺񍦛󱐭򼏇󩔣񇙃򓷇𯏨򇤽񌄇򌽓𦏘󥐹򅯓􃵛񺛢󁜽񍙨𲹾󭏙󪂹󵧃񳷘𮦈򔨾񏊡􎎅𡯫󱇺󨊻𻸐􀔆񎊽󍰆򺘳򔯘󨻈򳜋򻶎񷕊񠪽󍓧򡐌𙯔󦶈󎳛򻴾񌼛򥂽󍃊󓸼񎯍󣏼񻭛󫴚󬤏󎞼󋘙􁒾򈯎󞁡󌬫􋳄񮊞򐎺󌵟𐞔𻯎󐖙񬨫𫰪򉽸򐶺󋂍󔏫񮎴󉾁򹲻􃨃𚗈𚀼񋽓🢾󽎹󗛶𲎓󃳀򢅵􌠼񌞯򤛂𓏎󑨔񫚳񳳽󾕼􍠼񍏀󟳀򼏑󞆍󰉃󃳺𬳏򚀽񍐺񧆍𗏕󤖃𝼳򳵻򀂤񧠽񍠲򐸜񵏙󨚠󔉓󣶯󩩵򶜽񎁂󞢛𣏠󳋽񫷃񓸭񴬑󶬾󍰪򝒺𫯘󨑔𖇫􋶁򏘕𢶽󍞈􅓓񥯖󦢊󗳛򻵢񯭾󅒽󍖅󙄁𩯔󤘘􌧫򻴿񊖯𵶽󍍇򽳨󃯒󢀡󓝫򫴙𢩏𙶽󍃼򦭫𲯐󠇁񉪋𻳰󳹤򤶼󌶕󴉨򀯌󜂶򏎫𫲪򲇢򣮼󌤌򈠈񒯇󔉐𪸋񫰗𘅚󬎼󋴏𓁐񰮻򾣳򻜻񫨋񁱓𒠺񋃆򯰗𝎸󋬰𢖃󓯾𝦢󔀼񌊷󀜟򭏅󗚈򓴳򃲋򵥮񳈼񌰨򋾫󀏎󠇏򹋃󣴏𫦑𵄽񍉔󩀍񟏒󣍯𽄣𳴽񖷓񪤽񍓏񮋍𩏕󦆜𑧣򣵪򺢦𬢽󍧑񈐃󲯙󨪛􉃫񋵾򆣜𗶽󍜢󟥜򲯖󦋱񧅛󋵙񞟄򕖽󍑮𸤒򄯔󣶱󻚋󛴷񀻧􂶽󍉲񐷙񫯒󡫣񡣫󛴓𗦂􁶽󌾞򳭾򔯎󞐎񷣛򛳙󖈱򩎼󌫒󗬪􈯉󙇏𩵋𻱵񜎛񓊼󌉐񟢎򼯀󍓆􀀋󻮋🖄򐂻񇎏򞔼󄎩󅑚𺘳񳮥󌕯񬜻񋷃􄂰񜏁󔜥򳀣򓱶򙻏񩴼񌨍񦺓𳏋󜓴􏍃򓳋󣘫񢘼񌸵󻟶󥏎󟔘𭳃󃴃𛤄񀀽񍆒񛯇񺏒󣠃󛄳𣵇񪻽񔐽񍗮𠝐𾏗󧪠񏃃󋺳򢆱􏪾󎙯񶒴󥯤󲝼򸺛񫸅򮿜򿦽󍥞"
"𧎇󅯚󨔾񧷻񫴨񬗠󲂽󍢫󡓔򇯒󤠭򨗫񻵃񓬄󩦽󍉚󌲹𾯑󟁾󓵻򻳑󟇚񇖼󍂣񂄜򮯒󠉊񄒫𛳑󇈙𜖼󌡦󦪛𾯎󒉋􂯛񛰐򡷵𠾺󊪔񢑅򬎸󩠄򊳓􃰕󣢢򀶼񌏶񰢆󹏇󙛃񥹃򓳾󖱘񣬼񍅐󥂈󮏍󠇺򡙳󳴅񆥢𰬽񍋣􌴛񍏔󣯏􏑃񃷅򤉡🤽񍗒񞳓񵏖󣆦󌋓𓵿򱺩󮄽񍶠󦣡󨏠󱡾񃄓񓸧񣱮𴘾񎣨𥻆񣏪󬲻񚞛𫶶򮭻󩂽󍣈񂮹󻯘󧪔𳵛󛵲񹛀󕺽󍙂󁸳򲯕󥎀񴀫򛵉񕉨񍮽󍏼򜓪󥯓󢾰񽨻񋴩𵣈򡂽󍇸󃯢􋯑󡅾񵴋򛴊𒧄𲪽󌾐񉟜󖯎󝍈񫙛𻳅󁴄𺺼󌩥򽝦򙯉󘑫𪟻񋱐𞛅򁒼󋷍𲲋𱮹󄛿𧆻󫪹򰁉󣜹񋋂󿌌🎷󊖂𮺃򓯥𷪘񶸼񌑪򋓎𚏇󘑍􊡃󓲜򻡆􌌼񌯚򤳥󈏌󝰮񳖣𣳩𒫦𙐽񍃮񦊫󦏑󡹡񱜣񣴧𿮣𿔽񍎛𨞫򻏔󤴼񣋓󣵓񪤎𠰽񍠦񂛚񻯨󵞀񻴛򻸨􅮖򦪽󎀟򏟌񍯝󪐷􍓋򛶠񗖈𺊽󍠮񗮸񘯖󧞇񳵫󫶊򵹨򃒽󍉉򉞍󳯒󣝐󸐛𻴑𶾩񹾽󍌱񉚼򕯏󙛝򑛫򫳖󡁤񠆼󌢌򀎒򤯈󕶅󨃋򛯿𯙹򒾼󊿱񷋚󍮉󑴱򥡳򻩂𩫹񏒻񋯷񨖮񈏈󑥸󠓓򣳒򼽔󔨼󍅮򈵿󍏍󝆴񖖳𓳐񕂡󫠽񌳏󟞍󡏐󡔼񇧓󓴇򉿽򭘼񍊵􆑻𵏒󠰓𧀣񣵠򂱔񑨽񍑐񼊒𺏕󦴣񫔃񣶈򳅰򏰽񍳾򳊀򘏡󲢃𹨓򃹠򶳠񔄾󏖐𻭜򸯧󱤒򠽋񫷢󗭷򱒽󍞛񞱝򭯗󥚘𙶛𻶅񛌨󽶽󍎟򽙧󭯓󢻮󆤻񋵡񱴾𯆽󍈢󷝛󐯐󠗞򊚫򋳻𘡩󕺽󋱀򧤯󼯌󍅬򫖫󻲚򐯠􇘼󌨁򻓘񹮼󒗤𪟫󫯴򠀴󚲻񌀙򆱳󧮿󀡸񏚳󃬯𻛱񍐼񋼽𚻈򳎼󈣧􁾓򣱏򱳭򃴼񌥿󫶐󍏃󛈥󆯣𓲰󇃫󘄼񌻯𔦄󆏓󡸈𔩓󣲝񌿨􋌽񍀦񒊀󋏕󤡆󳫃𣴲򛐢񍤽񍢲𿍴󜏔󩛘񛬣򓵥򒗆񴄽񍧸򦔀𪏛󲄉򖊓򃹁𝶆𳾿󎓕𾥾򄯣󲻥񃷻򻸏󱠒񓲽󍴶󂟅򻯢󨊇񩨛񋵣򏿬񆪽󍫀񅍃򗯒󦘗𱚛𫵇񿺢򠖽󍆳񨐘󜯓󥜐󒄻󻴤񜌔򑾽񌪩񾣂򯯉󖋉𺳻򋲵򍚱򟜼󌰧򩥻򑯈󍀝򎪋񛰱𜑭󹎼󋲭񚡊󃯋򩣝񤨳󣰟򿬘񽮽񍃝򷷗𑏀󏐎򿑳򋭾򣴥󤠼񌥨򢵅񻏆󛏙󠪣򳳾񫝔􏸼񍑂󝫌󎏔󡸳𡉓􃵪𓊥񬀽񍓨󄩎𠏔󩷊򞈃􃵵򄱯򙤽񍠕󟽋򑏙󭗮򿈓𳷃􃘲󫔽񎎪񗷛򇏥󹗶򖝓򻻁񍦫𙶾󎁯򒢌􌯛󩻾𳪋񫶟񮶹󼖽󍢹󲩂󪯕󡤩򸞻򻳓񏑒񨎽󍚸񄺣􃯕󡡬򸲋򻴳𚑷𲂽󌹮𦿚񞯍󣂷𝱫񻲅񢐽𾚼󌐊򄺝𦯈󙽌󒒻񻷂񧗠񿦻󊸳𗏈񱮾󊥑󑽻󻰦򯟧𮮼󋝫򕻭񰎹󐁍󥆣󃫱𧜁𰨼񌤃򡳇񸎿󚜐񭴳򓲣𫱞󳆽񌲥򞐑򣏑󪌽򡎓𣴐𙓾󍀽񍃎񌾧򓏐󟆝󋘃򣲄𩩠󸔽񍇤󔌱󾏔󣨽񆹳􃶋񢡱𢌽񍒾󗢄𘏔󦊼𥬃󳶧򽻻𠠽񍙛񧤆񽏡󷲦񴚋󋷤󯇴􀞽󍲊𰠜󟯙󨞶񁵫񫶬򚪆󷲼󍠋󂞕󢯖󨞈򽬻􋵓𣈽󍞽󍎤򱐭򂯒󢋘򶝛񫴚𼇥򂚽󍎟𶶑񩏀󟁆򸬫𻳽󝙙򓚼󌭴󎆔񢎬󁡖򹋃򛴵𻨐𐺼񋨒򞙺􎏑󈣅򙲛򋰾򾋭􇺸񋸐򛀢򘏂򹟭񩴓򓲼󈍮񄤻񌧷򓙡񚏇󙭦򪐳񓳉󭞹񐸼񌵹󼢳񷏏󝾿򠅓󃴾񐹴򤼽񍓥񫑤󬏍󢯩󤏓󳴳򠕛𩠽񌬶𑮟🏕󥯣򡧓򓵮򍅒񈼽񍱟𐿅𦏙󬃄󬐳󃷈󫵙򡸽񎹙🵸򞯫󸧖񕦻򻹞򂷫􂒾󍾹𥬥󘯞󪾌񇝛𫶦󀟝𜒽󍫊𣆱󫯖󨘮􊽻󻶑񲫂󈾽󍊵򅛭򼯔󣹾򻨋񻴈􈂢󨚽񌩮𐬲򨯓󞁐򨣛󻳟󶤲򓆼󌳰󸕄𼯌󡛤󳍻򫲭𯘉񊚽󌤽򿀬򙯐󉀖􈷻󋰔󳐴񴺺񌂂󶭳򝎱󚴠󠞛񳤾򬯉񙮺񌋦񏊧񨏔󖶝󲠣񃲃𘘨񤈽񌒽񩪨򃏋󣝃񡬻𣳪󱘘󈬼񍷒񧜱󹏙󢦅򎂃񓴴󞿳񫰼񍘚𛙠󎏙󧱧񆾳񳶆򕻬󞈽񍬳󭢞򕏝󰻤𞡣񓹓􋘧󭄾󎥨󸑅񘯡󯾽􎯻򫷎򯂐􉎽󍤅򏜥𤯘󦕉󶏛󻶀򤬔𓂼󍒙𚅃񙯕󨥜񳷻񻳇𦞸򛊽񌋘󠐐𒯐󟽐񜠛򋳒􌸡𗲼󌷀񵅾󄯈󘦛񘺋𫲤򡂴𱪼󌚑񔱥񿯘󒯉񚰫񋰩󖢹򓐺񌪮󌳨𖮭󋇌򩃛𣴏򒿇󿢻񋧠򯍵󊏂󋝽񰝳󃰘򟏓򑨼񌋨󙌶񦏍󒾢𐍓𳴭󿜏𒐼񌛇񴾺󴏉󣅆𬯓򃴣𻂂򣰽񍌯𖐭􉏒󭣀󏩣򓴪񞢬񱼽񍕈󛆾񲏕󨴪󷸳񃶈򲧼񼔽񍲨񞦠𷏢󴍩򠤓󃹼󆐝󻺾󎗃񺘢󀯢󱨫񖪋𛸀󭷧󨆽󍲀󴮩𧯘󦘙񕲋󛶠򃙤󓂽󍜔򐵘􅯖󧜲򗗛𻵚񟦎󝾽󌢊񢌡񆯔󠐠󿃻󫴑񊹴򾒽󍀤𘘭𞯋󟑒򱷫󫳩󁣠󌒼󌞴󭆱񕯂򨊹򇻛򋯷𴺜񊚼񉛢􅶃󑮬󓆣󫴃򣲅񖨡򅠼񌌠𨋧󡎿󘕟􅟣𣲐󗁐􊔼񌢱󟓾񩏆󝃛򸒓󃴤𖚦􎄽񍀧󾸢󙏎򽁙񤂳񳴻𗓚𻨽񍪞𮴓񹏕󪫷𙭣񣵸񒴣󹈽񍥽𪁛𚏚󬥺򂽣󓸐𤮯󽰾񎎄􋟨𯏣󵫡􎼳󛸄򸩑񇒽󍤲򋒅􌯘󨇇󷍋񻵳񴸱򔪽󍗙򈀒򃯕󥋤󔪋񻵋񊀱򜪽󍍡󐯬𬯒󢔘󍦛󛴞𛌀󆖽󍀭򭍥𶯏󞧲񺒻󛳙󖩤񤚼󌬲󡃂󘯉󙅞󃎋󋲂񹗮񴚼󌑻򫋃񺯂󐑓󹜛󻮢񩁑󤞻󋃮򨾚򴮠󁋯𒣣󃭵򺥫𺸻񋲙𭿢𡎿󐱊򭬣󣱈񷆄񤀼񌝪񲞘􊏈󙍂򐣃𓲝򿶌𮼼񌰲򱼱󫏍󞬑󭂳򣴁𝭜󩐽񍅡󾵵󑏑󢉪򐈳󳴧𽻮򪰽񍍚󙍑𙏓󤭘𸬳󣵒񰟽󼔽񍛵򶈤𙏘󻡿񔆫񋺈񃪂􊮾󎃎󜎀􇯞󫍎񴠛򋶣󫧭򕲽󍥭񂐃󸯘󧁅𣦋򫵌򱋘񡒽󍑢𺌞򳯒󨤌񏩻񻴭🥷󞚽󍭑𿔯򯯒󠖀󏈛򫵆򬣖򫚼󍀨󥨆񁯎󜅭񕓛򻲮񳃋󕺽󌿍􋍹񇮹󔮀񆨣󛯤󽌲󑂺󋌆󑵃𤏌󐥍󫒋󓳫􈌟𝼻񍍴򑔆󼏁󝟴󞭣𓰇񰸛򹐼񌆠񼰗󱏌󜑑򠋓񳴰􆯐𼐼񍈿񐛬񩏒󖤻󎢳򓵋𦰑󌨽񍁘񼱠񒏕󤁊𰜳񣶀򜄻񦴽񍞙𜾡𚏚󫇌񭀳𳸋񺹧󭐾񎤙𶒬󺯚󨱮󝢋􋶃򐱙􇂽󍟙򛻩󘯗󦨺􂹋𻵥񯞄󪪽󍕝󫥍񤯔󤚫𐛫񋴼񂨊𬲽󍋁򢴕򮯒󢎡񨇫򻴠𪺟􇎽󍅓򶭽򀯐󠇾𔹻򻳾󿘲󟲼󌸣󬬄𣯌󜙋򽗋񛲴򷬝񮦼󌤦𴆭󙯈󖭐񖆋󋰺𩵘񜦼󋹘󰚐񊮻󇢉𷁫󫬶𐿏𑶺񊾝𞞘𐎶󈳻󤨳􃯧𘱹򤌼񌊐󧇡􈏄󘅿񷠃񓲌򦇅󬔼񌨿𜲿󠏋󜩳󵿣󣳗󷸐󆨼񌼫󂬒𨏐󡐼򆢓󓴛𸶁󞰽񍎿򜒋𔏔󥟘𖻓󓵤򎠗񿠽󎎫򜽲𱯞󫤗𜨻򋵸򫝓񏲽󍣐󔾫򚯖󦯱򑦫𫵁񢄲򕞽󍒇񊳘񊯔󮋽𞏻򋳾𗐈򢚻󍆌󵀯􎯕󪸮𷚋𛴄򼝊󜆼󌋙􊇎􊯐󃲨𦐛𫴣􎩮𓮻󌧻󰯓񫮺󖝇򝆛𛲎򃕽𑦼󌏲󩞟􇎓󚪰𻢳󃱊𺵑𭈻󋡁񕳼򴏁󡯱򨿓𳱸򦺞񶼼񌜣򾃤𢏉󑼬󆏳󣳆𢓃򚪼󋽨𦮴􈏔󝋘񆟃񣵟򋧤򣔽񍈴򈕭񥏏󜤷𿭓󃶉񠨔񣬽񍉱󥰂󺏔󫑪񽯳𓵺򡠢񊐽񍲜򊞪󣏟󵫑򣍣򣼝򮭘𢎾󎄸񜓛񅯝󬍾󢑛񻶾󑌓󿺼󍒕𨫢񂯚󤼋򡎋񋵞𨯨𵪽󍓅󞪼򀯡󦍡򥴋򛴈𣨣󷎽󍌰󅄥񶯇󫦫񭀫󫲅򊪺󤊼󌦂􌛋󏮼󢾣񒞋򻱧󗚑򄞻󌞦􋴿􌮽󗌧𴎋𛲊󾷒򌸻񋭟󵍡򗎢󋅥򈳣𣮕𝏞󼠼񌚰𞲰񽏉󕷈􈸋𣲄򥮐󝔼񌥦򼓉񩏋󞅙󟷓񓵃𔦠󙴽񍂈񼃣􍏋󓼃򈐓𳴹񀳸񯄽񍎫󾎭򵏔󨬂𶙃𓵎񤽑󗀽񍙫򌽎𻏘󩣉񢩓񓶔򹢝񓜽񍰩􊟹󾏠󱉠󕙓򋹶񉭧򔮾󎃒񛅥󫯡󱼴􌸻񛸗󋋯񁒽󍲓򒺤󎯙󧨊󓰻򋶏򕛏󿂽󍠖򋑅򬯘󦆎󯴋󫴈񼊛򖺽󍢀𼵈񵯓󣕿򀾛󛴧񱚡󯲽󌸊𤻵󆯐󛸢𑖋󋴄񀮉񇲼񌬈򿠳󭎸󓕂􎏋񛬪􄥜򶶼񌫇𡂚󐮽򼘇񤒋𳥻񘇆𲬻󌋧󬸲񡮸󐻇򌏳񛰚񏠊򚀼񋐩򕥥򐏊󑱙򎁳𳳄𘯘󜴽񍏂󷜺񘏏󠩫󝡓𣲱򒄢򘀽񍔣󥼩򙏚󧼠򂴃򣶋򹉙󍌽񌱎􀆶󥏚󬛟𝇳񃸖𱜧񝼾񎐻󒫁񮏫􀰨򶴛󋺌􍻷񔊽󍱲񏖅򚯚󧔟󷰋𻵰򔡡񼢽󍖝𴊯򱯓󡌀󁆋𫳌񤡾򮊽󍑯󝅴񾯑󠣝􊠋񻴁𕹌𨦽󌻾򸞙󼯋󘫵񑝋󫴒򧔈񝢼󌤬񱾟𸮦󒳪񌼛󫲊򱙉𳚻󌰖󼬉𹯓󕨆񂕋򃰁򙰜򡌻񋨙񦕌񍏃󔉴􉺣򣱚󓣲󤈼񌑙񽌞𖏌󞢡򧤣񣴍𬏡򚊻񌪽𠃍񒏎󠁼󻶳򓴆񐿌𧔽񍐟񕝧񸏚󤏈󥵣󳳰򔹊񿼽񍈯񪤢򮏔󟨢򝡓󣵟򃶓𽤽񍕎🅊󖏘󩘣񤋣󃵷򥕝󔸽񍵩񈺡󔯫󵻜󆬋򫸪𔸽񷖾󍺾𠜸󴯜󪖫񮊛񻶔񰚬񔾽󍚮𨑾􏯖󥒶񂻋󫳮񠇄󕎽󍌂򫱼󨯔󠌣𻫛􋴂󡗢򃖼󌻔󛆤򐯊󟸱򄢛𛳟񤤷󩪼󌡷􌩍񯯂󒃯􌫋򻨟𥮤󕚼󋑷񂙬􆏅򵅇􈧛𛦞󇴓󇀼񊨈󳸰󋎹󉼾󕤛󣰙񂇫󚼹񌨈􇈂񁮋󙢺񞭣󓲑򶽍𰄼񌼁񱁄󪏎󣔏񱈣򳳰󼒜󿼼񍄧񸥆󂏒󢷑󆐃𳴠󠛫􀨽񍜕𤙹􈏗󦺼󦅣񣶆򣽳󤨽񍩀򒒼򃏝󰉻󙱳󓸠򶧱󵀾󎩪𕎈󶯦󵎯񃪻𫸚𡀙򕢾󍼠󶂓񎯞󭍔󀎫򛶄󁉷򘒽󍌓򌊉񋯚󥰝󴺫󋴓򬳺𤎽󍆗󖏌򟯂󜘴񺊛𻳄􋣽񡂼󌲃󌤧򊏚󫎲򎾻񻯢񢍹󕞽󌉧񒏥🯇󖃞󦏳񓯆򿁣񼨻񍅼񜳃𱏄󓠍󹼻󳰡򽫉𜌽񌕷𘓕񡏄󓀏󾻣񃱒󀯰󡶼󋕀򮯥񚏌󘾋󠡣򳴟𹯷򠘽󊮻𸦒񣏐󕰝񤊓򃵕򫅣򎬽񍎦𜿣񔏒󚋷𲣳󳴸򹠴𳴽񍠚򈹡񚏏󧂂𤊃𓷶󎠣񧨽񍳯򃚚񨏠󱶑𠝳􃹠򙂶񚞾󎉾󣹈􍯚󧩈󦡻񛵹򡙹򽒽󍓒񃺤򛯔󟈍񹒻򻴥𲎁񈆽󍍏𹈔󉯈󣋑𐭋򻴆𘑵񙶽󌥳񎎄񠯈󡞻򀫫񛱻𓱏𥒽󌣚󠌆𣯄󖌟񨶻􋰽𗹏󫚼󋙝򌱔󺎿񴷞󮅛񃲪𻖕񉼼񋷝򏸒򛏀󎓩󢧓𣲨򶎈񙼼񌿨񪌊􅏆󘴣󫻳񃳴򦜸񧴽񍀰"
"𘤐򼏐󛣌򑡓􃴎񺣈󄘼񍇍򄚺󼏐󢈡񔇃󣵍𿴥򜤽񍖇󨓤𓏓󥐂􁷳𳵭񨳿󔈽񍌈𗯏𗏔󧄚򥐃򳵼򠿖󃈽񍨻񥦇􏏞󱝺􎗃򻾌򖨿𕲾󎌪򆼮򜯡󭊳􆃛򫷴󷓥򮢽󎌔򃲑򶯚󩾕􇪛򫵜򰐘󱚽񌹽񫫥򾯖󣯞򈜫󻭃󺧁󛚼󍏷񻶓򣯘󠻉􅔛􋵊񦼑󬆽񍑢񂢇󖯏󞚂񠹻򫬁󇗧􃢼󌨆𱌻񊯗󞵺󥷛􋰧񋆃񡘼󌃸󌥩񸮳󛗡񉈫𳯩𱭀񛤼񌭘񘊦𡏄󘣥𧫻𓲹󞝫񦜼񌷒󯴚󟏎󟜭򔜃򣲃𔏜𡠽񍅏󂵒򭏒󡵲􍦣𳴬𼼃󭈽񍈫𽚜𗏓󥉘񡺃򃶦򌺗򱠽񍣆􁚍񿏙󭁀􊖣񃷮𝬮򥴾񎐌󡉯𻏨󷨛󏪋󫸠򧤱𤲽󍡾󷵜􇯜󩁡򂐛򻶃񯃵󁺽󍔿󶮿𘯔󠷞🞻󻴤􆫕󰊼󍂷򂇿񇯙󕱊򼪻󋴩𖔈􄊽󌰥򽗫򟯎󎂎􎰻򋳕񙐟🪼󌻟񪥋𱯌󘼔򕋛󋰘𵣗󛦼󋣎󠪊󱎮󎑼􇶻􃴀򮂅򃬻񍂁󲝁񚎼󔮅󘴓񃱅򊧌򔸼񌳇򺗍󧎼󕤳򋰓򣲿񶅰򐤼񌗚󷤕񆏓󠁥򔲣񳳣𬮯񶘽񍄍񱶡󣏖󧫉񤒃񳴳𲧖񏈽񍅖𽁸󡏔󧹋򟵳򳵞񶴡򕸽񍜼󺏷𚏖󤶌򄶣􃶂򾈆񃘽񎗬󨑉󨯪󷥱󊓫򫸰񅾇񥚾󍽳󭤎񒯙󬳔󝺫𛶾􌘡󒖽󍫦𒳑񑯙󞤗󮅻󫶻򱢅񏖽󍭵󱯱򐯘󤂤򝳋𻴡񰷬򷆽󍂝𽨝񌯑󢕯򉐛񫴥󷔵𓺼󍚟𛴁򟯋󃝥񜣃񻴪򻤅񃶼󌔸𝤊󰯄󠒓󚣻󻴝񦝑񵌼񋵖𽹷𖯁󚱧񋘳򫴽􈤢򍐺񌤺񷇸򆯇󪍖𬑣𣳙󃳘򮬺񍉰򻸄򿮲󡸼󛩃򳶗򡼣񽸽񍎅񕬁񛏔󨜣򫆳񃶣󁅢򡐽񍣉𡦾󅏘󥚢𨑣􃶯򼫘𗸽񍘂񇑪𙏠󰾹򮖓񳹛򮊾򦘾󎺜󎶰󓯡󬏎񟵻򋶣򪍬􌢽󍣀𖹀򨯖󢀥󹫋񋶊񛸁򁎽󍇰𞋘񀯓󢯈𓧻󫴙􂙾񼶼󌻱񾑸򺯎󜷨󿂫󛳰󧌲𙚼󌞨󏴦򏮻󑇇򷃛𻲉񀐴񉎼󌤁񇽢򈯉󐹗󬠛𳵓𘍿򋺼񌢋𚬙򘏎򤚇񵧳򓰯񪬗򭔼񌩔𯷫𑯡󙖤񲹳󓲃񧹳񱬼񌤋𨜎򉎱󛙒󜦣񃳸򦟧󲼼񌖿𔹙򕏣󠮮􁤓𣵋𹲲񑐽񍘨󖎱􈏕󦐷񽺣𓵚񃴱󬸽񍡋𷷡񜏟󨜷񩈓􃶜򺀾񪄽񍪀󾿵񔏜󱔴񎨳􃹟񝔪򕆾󍽛񭜁󔯟󪤌񛖻򻶧򯗹򚪽󍠽🚚񙯕󧇪𓿻򻴮𢰉󫞽󍙭󦳪󟯓󢉶𯱻𫴯񙊍񨦽󍐎򺳕񧯐󡉴񖤛𻳷󇰹򡞼󍛭𺥅󬯎󍒇񌖋𫴗򜮵򼰻󌡫􃄦󨯕󔺢򑾛􋱙󋙆񧞻񋏸񯰦񔯈󚪒󣾣𳭉򽈓񅘻󋹃󴾂󞎿󋫽򛶫󋯶򔶅󷀼񌽧񖷊􍏋󜛆󙥣𣴪􂎻񹴼񍁵􇅻𷏐󤟞󳤃򓴪𵠤􉬽񍑞񸂺򌏕󩓧򣘣񣵚𭭮𒸽񍠯񩶅𰏘󪛯󘓣򳶥󇇛𨼽񎆹􁪩𜏡󴺂𦻳񛻹𭰰󥢾󎁌񮚯򷯜󪺋񬠻򛶂񱖾򱦽󍆯񋋐񊯕󦧱񪸋󻴽񇤊򁒽󍠚󑄦𣯔󞑒󝓫򛱳󡳈𛒼󍁚󀯿񵯗󜉨񽒻򻱹󔆕𨊼󌀶󚙱򛎹󈊚􂫛􋰫𛹎󺲼󌥼󟤃򽯅󎪓󑕓󣟬􉧵𯂹񋫦򰨠򦎾󐽲𻗓򓮙򝋠񽨼󋓟󎰈񟏂󙌟񩠛񃲉𜬱񮼽񌶁񖄻򏏍󦳇񾁃񃴟󞊾򄤼񌌬󊕠򎏖󌢫񐃛󃴢񂹼󙺻񍑲򢟑𐏕󨀙񇕃򣵅񞭸񜴽񍄢򠰁𞏘󨐓񏲃񣵣򦨏󁨽񍳑󄈽򸏠􃇟𢋫𫺎𡦪󖖾󍴈󂏧𑯙󩬏𠠫񫶄𫃉񳲽󍜫󸎃򎯔󥍈󘎛󋴬񞗇󔖽󍔚򰿇򿯚󢴆􆒋񫵑𴸞􍮽󍚥񻫮󦯑󢒸󨫋񫲮󈞝򳢼󌷫𼏊񥯍󖅗􋐫𛱯񓳌񦖼󌮙󺰱󟯋󖽕󢄣򻴥󺴃𹂺󊲔򗁫𬮺󔭇󅶣󃮎񫆧󚼻󋩛񃈻񉎝󗀇𲩳򻰧󈗵𭐼񌳂񭍍󀏍󞠓򔋃򓴀𕟫􅀽񌜾񙃑🏏󣮳񧋓򣴰񌛂𙀽񍒋𨟈󀏕󣼮򜧣򳵨򋗥񒈽񍗶򆁆񢏙󪃡𼢓𳷺񂸭񨴾񏄋𵇻񏯨󰩒񚚫򫷶󎗳󶶽󍰟񄊺󳯘󨍇󄜫򛵺񦳂𹺽󍔉􎣫򵯍󮱚򁨫񋵑𝷬𥮽󍎙򏉀󿯍󟃌𺼛􋴫𝛐󫲽󍄭񪤔𞯉󔝕񐕫𫴌򜓈񧲼󌤄󈛥񽯅򽢄񺐃􋧩𴫞򦎼󌐰񔳂񅮨򼎝𞨫𣱖󜒍󳄼񋫌򗀡𽏕󋁼𮑃𓳁򞅸񻬼񌧄󰥷󼏑󛍈𛪳򣱾򾪎𿀼񌼒򅷀򟏎󠪡򀙳󃴢񀽡񛬽񍋯񋜃󾏖󢽅񧿳򃵼񲸼񀨽񍛰񬧇񈏕󤒋𬶣󣶗򷯴񧬽񍮃񦴡񴏜󰊋󼧃𓸥񕨚񎈾󎫚󝢂񦯤󳌑𣆋𫸢𓸯𔊾󍼿񻃘񹯟󮧜򵋋񛶬򄵰򜪽󍪨󼑡󝯓󥞋񆒋󛵞󲎘󋶽󍅀򚐦򤮴󑿹񽶛𻶴򖭂򕪽󍄾񺡔񦯞󠞺򷌛񛷅󶛿􇚻󌻫𜁛򁯁󡙤􀑫򳨯𦳠󀮽󌾽񗶒󶏛򾴺󦙫񫲇񤉚󎆼񌱔񸦥񾎼󑑊񦥃𣴘򛙣򬺽񌢷󤌎򑏉󣱴󸷣򣴯󫁻􌤼񍍕񁚫񶏙󨹟󽶓񋰽󬟳􉨼񍧥󞘂𡏓󧝲􁃳𳵙򗽩񌼼񍡷򆛹񧏘󨄠񌘓񣷙󙓩󎀽񍿐󇒆񠏠󰆕񇘳𓸿𥌻𞶾󍦗򍈪󣯘󨈷􍱋񫵼򈵵𗚽󍝚󛴰󣯖󦣲񼊋򛵤񰲣򵢽󍖸񌤥򸯕󤶌񻛛󛵂񀹘򑚽󍉹𳼖򆯒󡧳􀱋򻴑𕥥𾖽󌾯𡃘񘯎󝍽𢽻񋳂󂨷񩂼󌧽򧃤󃯉󘬐􊥫𛱻񤅓𵾼󌋾􅛚򰯁󏊐󌀋񫯐򗳑󜎻񊑜񆣚􃎰󆟡񎄓𳯓􋇌􉸻񌈭􋲌󡏂󔁝𿏣󃱣򅬝񧨼񌠃🢗󫏉󛁻򎭓𓲿󞁓󵬼񌶟񷵀񫏎󠅘񉷃񃴇𠬟򠬽񍆚𩘳񟏒󢱪󓏳򳴸񔻟񱠽񍓒񞴹򊏕󥺐󗶳񫹺􄐇򦂽󍷙񩗿򼯠󪁃񊮋񫶵񜋹񭊽󌡘𽁐􏯓󧸎򾁻񫵗󷧶󎤻󍑆򎽹𩯖󛱨񇟫󻵣𳵁񖒽󍆴񇧋𐮷򰙑𒜻󃵔𗹾򡎽󌶜􌰥񫯌󪐉󽎋񋲏񕊡򓞽񌇕󯼒񅯀󈝮񈬓𻯟񑴑󹰼󊨨𦚸𢯑󡞵󮨛񛴊󉃲񼸼󌎚𻊝򯏋󈓪󯋃񃱟𼶅𡌼񌯉򁕾򒏑󑤑𪮃𣴜􋭳򒬼񍁃򮣴񾏊󞹱򨒓𣵽𣖭񖀽񍉺񇏳񰏙󡵷𦁣򣶚񟑉𳌽񍡈𦓗񝏞󨲭𨍣󃶔󼹡😽񎂜𛲡򄏣󳹰񠣛򛸀󃍚񅲽󍛌󆎓𿯚󨜲􃔫󫵵񯱼򳦽󌞄󝱗񠯔󤬅𤬋𛵓𜺨󲶽󌲒𑨅󦯖󈑉󀨛񓴡󹷅󔒼󍀬𜿒񒯌󟐳󪞋󳰭򣣆򷒼󌧇󱇰򋯈󐛣󕛛񻯓󉪮𾊻񌢍񅀐򘮾󓥛󥣳񳮵𦂙􂢻񉘾󜳙𯏄󌢁󋷣𣱋򬂓򐄼񌏒􋹯񜏑򾠵񓎃𻱂򭫘񞨼񍀣󞈿򾏄󠏉󽐃󓴛󷐯󇠼񍉇񪤜񼏒󥄟𛠳򳴮𵷌󷬽񍨀񮳱񈏚󦊤󝤓󣶄򒁑󑤽񍝴𡵵񀏙󩩤𑐳𣵉𻢛򅰾񎨧􅯵󩯮󸏟􄂋򛹴񙔡𧖾󎍹򊗚򹯚󱑶𪋋򫸂󴿨򃆽󍰀񝲧򱯚󩾖򌭋󻴴񍭰󲒽󍘮򇑀񂯍󤴐񄘛𻵂񤶝򘚽󍋳򞞼񡯒󡹦󻝛󫴃𧆒􊂽󌸨񄁳𑯍󝹯𹦫󻲶󊘘񴮼󌞆𡦸򦯁󚄤𒩳𻳨𬖜𿆻񌘃񝀩𼎽󑁣򛙣󓳹񱙹󬴼󉜇󵻧񐏋󛭛񹩳򃳬󺼞񰈼񌾑𕮡񤏔󠻅𕅣󃴖󨯕󵬼񍉤𿮠𭏓󦙒󐛃𳵋򔓯񦔽񍝰󌣫󲏕󥻠􃕃􃶃񨧲󣰽񍥠񸨚󙏛󯟡񤧳𓸧򚞞𴔾󏈽𞎋󪯥󴹬󣄻򫸬󓚂񺚽󍽖󙿂񢯝󩃗𥫻􋵷񕤳򨾽󍠮򉫖񃯏󦴊𧽫򻸞򑎮򂖽󍛧𵉲󓯟󨈘񿇻񫷉򂷇󇖽󌷵񍶞񾯓󠣫󱘛񋯳𙊿򼺽󌿘򢷀󀏖󊩨𨖃󫴐򹖡𯒼񌟧𯞒򓯉󈓖􁆛􋰟򒵡󪆻󌣣󯌒򼮳󘮁񧓳􃰛񑚹򋞼񍕗󏨸󁎫󁍵򤕃𛮂򹯘򓸽񌔃􇹨𹏉󐭸򣉃򃲭񎇌񊀽񌹖񥯀󕏏󠢄𭘳򳱋𯉳򼐽񍏾񓭙򳏓󣘚𴿓򃴜𱎇󞨽񍭛𻽪񹏙󮣨􊺃򓸘򥛲󜺾󎦿󁂁񏯦󱲎󤣫𛸝󪾻񣊽󍶮󢭲󛯠󫉖񊚻􋶶򖵇󛾽󍁯򇑪񛯟󧾜󑛛񫵞񟒅򋺽󍒩񡽀𙯕󣪸󂜛򋴬𰟱𸊽񍕿񷖃򕯖󟲿𿻛񛰝󳧘󠪼󌴄􊣴򰯒󛃐󢘛񋲜򛏬򹮼󌝢񓊥𛯍󑛰󾊫󻪥󓣂򺾻󌆔򆶏󙯊󑳁𵾻𛰎𷴭󖐽񌒿򹃳𓏉󠀘󖯓𳲦􃙓􄤼񌯷𽜞򽏓󉷉򆥓𓴐𧣓𮼽񍀎󭲴󄏒󞸏󿌃򣶅􀇊𼄼񍬒􎼶􅏗󩨯􃲳򓶮򩚂򘠽񎂺򴒔򫏣󷶾򅪳𛺦􋡗󮞽󍯘񵓴򌯙󡸼򥔻𫶈񶲄񾎽󍒄񡇊񟯔󣬃򤀻򻴩𹻊򲆽󍁱󷉖󼯕󣄴𗷻󻳹󙹪񢮼󌣀𓨛󐏏󘥹򛀋񫳈􏤜񎶼󌧡󅿬񫮻󊤁󖦻򫰱򼇣󪲺󌑌𒥞񯏁򽰭򏛣󃯰򙑂񤜼󌨚򐝒򙯃򣋏󪒻󓱖󖤋򔰼񌻘𑤺󹏒󠅑𭑓󓳠󨂐󐌼񌺃񡥈󒏉󅸑󑛃򓴋𬽑􃐽񌢌򁏒񈏓󣍩􈂃󃵻񎲜󝘽񍤍򹝦򖏔󣩏򹓳򳵒򙰈򆀽񍥦󚗑񡏙󩁖􂉣𣶷󎑳򱠽񍶓񋩝𐏢󩪹𐅫򫶄򍴽񿲽󍝁󅑨󹯖󦊗󆕫򛵛񨷨񤮽󍕆󬽃𖯔󤦖񏆻󛵆񓿤򨂽󍎷񇙓𮯓󢧲󟎛󫴞𨀧񒲽󍄓󇈽󞯐󠒌󴁻񫳸󻭅􄾼󌸞񇘓𐯍󛦁󗒻󋲮򱦵򹶼󌤪򞍓񳯇󔡁𞮫𛰝󿆔񐲻󋱽򧟽𽮹󄃾􊱛􋦸񈬒𪴺񋋛󲗩󚎹󍱍𠧃񣰃𷄾񪈼񌑀񛅝􋏅󗁓𧭃󣲍򺹼𷌼񌮑􆗈𶏌󞂯𮷃󓳶𘼝􃰽񍄞򦐧󥏑󡷦񰆳𓴤𻔛𹤽񍎸񢐇󍏔󥡚񯯃񓵰򗃂񦌽񍣭򽻹񮯨󲱄񊣋󋸗󭼾񭎽󍮹𵡨򦯜󩦲󩋻󛶃񽻢񱎽󍦷񪊃𖯘󤎜󟈫򫵗񚛄􅪽󍈺򥝨𛯡󪯗򲒛񛵙𣫀󆮽󍀼󒄡𕯅󛩏򪗫󫲕򧏨𬪼񌩟򮎷􌮿󇚴𗄓󋰪񰝐򂆼󊀠񁓬𐯀򚦺򥬃𻭛󵋬񙨻񌑘񪨠񫏄󞎝𱠃򳲒򡬣􂘼񌭗󋇋􆏏󣜺󓃓􃵓񗜴􋜽񍌄񌅷󉏌󥒄󰈃򣴻񕳚󌠽񍘕񡚢𱏓󤬓򓓣񃴃򁪏񅈽񍥨򆘙􁏘󩯺𸂃󃶰󘨳򵰽񎆺񆴔𼏥󶑉󦓓򓺆򷦋񩐾󎪇𢖂񧯨󳵎󇶫񫸟𕎙񿎾󍯒􎉜󭯞󰋭𶄋񋶓򽧵񑪽󍛯򳖷񨯖󧜲𥑛􋵁񝢒𰲽󍗄񎿻񻯆󚁯󷋫𻴉𙩯􄞽󌪋񅤿񌯐󨩭󂵻󛱪􏎎󶊼󌲾􆚫􎯖󤆅𲷛򛲨񏮰񪊼󌆀􊑂󅏇󢴱𭔛󓲇𜊕􈎼񌁠񦉠򃏃󔠺󝽓󃰭󔭐𖌼񌧦򥐏򒏈󜔟򘘓􃴝򃌛򊈼񍂍􂂏󜏐󝦉򗘣񣴣򐃆𱶻񍎃񙠓󋏖󤘰󾒳򓶝񧟡񔼽񍜾񱼉󋏙󦶑񺙣񣰼𞈀󵘽񍘧󹓎񫏚󱔯󫪃򓹕򳚎󹊽󍣉𼜐󸯘󧏰񍘋򛵧񪔌𤮽󍕏񫘠󁯔󣹮򍟋񫴸񅝺󩦽󍌃"
"򖜌𮯒󢓙򶞫𻴜𦘼􇂽󍄝򓲮𘯐󠑔󱷫󋳴󹫇󳆼󌶬񐖝񓯌󛡕􋘫񋲥򠁳󚎼󌠑򾙗򯯆󕛹񘌫󻰭𮊀𻶼󌃭񨾓򊮽󊭽򬨻򫭦󹍯񹆺񈎕񬣻􈎵󋋒򜲳𓯘𷎳񪬼񌕅񛅠򲏆󗩙񬸣􃲒򷚵񨴼񌮇񤋋򟏌󝦄󽀳𳳧􏍣񜀼񍂄󪨀򡏐󡛔򬣓񓴣𻧴󍴽񍌦򶿺󄏓󤞖񒝣򓵐񱖨𮤽񍙶򂻃𥏗󨡿􇷓𛻏𺮷򙪾󍳏񓰲񿯜󪦋𽚻򫶍򸠛󽲽󍙌񽨣󍯘󠏛󜥛󻴿񒔆򡺽󍎄󞨶򵯒󣭒򶃫񃪇􌇜󿖼󍅱󭤇􈯂󛢻󀓻𛲄򷨆󑢼󌤁󧛄򖎺󃁤󺭻񻱈𖚱񰎼󋗫𬁊񭏖󚟖𶂫𣨾𥌴𠤽񌢮𻡃𓏍󑣀𑿣򣲚🍊󥀼󊕆󫼗󊏊󐡦򋨃񳲻𴇄󛤼񌧅𛄏𤏑󡼷񇃓󳳙󷕆𗠼񌰔󮛖􋏓󢍑򶙓􃴰𺮮󁀽񍎧󻿕𐎺󤪥󭜣𳵤򂰙󌐽񍑚󏙪򰏘󥩎񅘓򣶩򸎌𼰽񍳰𣝺𓏠󴢞𓅋𛸬𢸯񂆾󎁗􄍪󡯝󩛺󤩛󻶀󮌇󑚽󌾽󛇓󳯖󥗳􁗻򛵛񜣃򰾽󍓮𐂎󕯙󦘀󤱛󋴱𺋨񜺽󍇡򮃩𳯂󦃤󍭛𫵃󁚲󷾼󍋙󯚵򳯌󠥽󖆛񋳮򡄗󹦼󌤻񗋰󰯅󑜸𞷳񓲇񈜵🪻񌖗򧒿󬮤󗷞񔴣𻭽󚡃򓎺񍅕󹺱񲏐󑼥񿀫𳴭񀄩󠺼񌕥񎎫𲏆󡂀򸬣𳵯򔵩󤾼󋒣򏜦񪏍󤹺󯴃򣶀𓂬񽤽񍐇𐂴򅏕󦘽󛁃𓶂򖴙󵀽񍡉򕉁𵏜󬞍􅞓򓸋𹕠򂠾񎊮𤚲󔯯󸶀񩅫󻹕𵓽򵞾󍽄򅻁󭯚󴃡􊞋󋵼򊆄󳞽󍘺񙓒𠯕󤹘󬶫󛴸􋄔󌺼󍉏񓉑񪯉󜶉򘉫𫱱𿜻񮒽󌻻򣕟𦯒󢼡𵼫񋲶򶯌􍖼󌥜󺖲󾯈󜖉𚜫񫯔𛗾󼂽󋧆󒖏𺏈󛿌򕉛񫳗𽐆󞬻񌠢򩧱򘏑󨃁򹰛󓰢񈤵񝬼񌨢􋘢򁎹󐧊􅝓񓲺򷻓󶀼󌳊􎿎􃏌󜩻󾴣󓳘🌀󠈽񍌧𳝦򐏒󢿂򙧳󓵓񥓏􆄽񍗒񛽀򸏗󥘜򔔃񣵳񶨣򹔽񍡱󝧴󍏙󫤅򞇃򳷽񃖠򹸾󎚢񅟘򕯡󰃈󳂫񋷠󆅔󒺽󍪑񶘓񌯚󫾩򉳋򻵪򢻛񻞽󍘕𷻋𱯓󟅹񳵫󻵄񄪴𪖽󌿩򣶦񆯑󣂿𠁋񋸓𓝏񜺽󌲪󕒶𹯏󠀃񬩋󋴨𚍓𹢽󍜉𴼏𼯄󙦉򺃻򛱁𬲅􀮼󍗇񌔿񂯆󘚍󃭻􋰌󆳫󬄺񌰉񢑐󅏉󐔣󗳛󛭿򶺵񁸼񌽐󎹒񂏌󝄢𓛳󣳨󼙇򻈼񌾲񉟁𨏖󐺂𮸣󛫵󙲬󠸼񍋖𑋎񔏒󤗕𛹃񣴫򒆚񻐽񍡧󶿷򣏚󥧵󛥓񣶟󔦫򭼽񎁱🜏󃏡󳚟򪄳񃺅򋨱󭪾󎏣񣘪񎯢󰩘񫍋󋶽󘸑񧂽󍦠򋐻󺯙󠓣𒁻򻶞񦅬󾦽󍓱󓱫󹯈󢢩񰓻􋲢󈶦󏆽󍖾􄮯󻯑󠰾򥜛򻳁𛒘󏊽󌾒򮝂󀎿󝸠򾇛򋴠󆍇񽊼󌘘񔌔񱯓󗇵􆩫󻮟򐗚򦖼󌭘󲓥򫎸򽟋𮙳󻰇􀌧򧎽񌶏󧏚򫮲󒄐󼘳𓲲𮎹򻼽񌆤􈗢𥏊󏜻񞙓󳳠𴁤򤴽񌳉󼇷󩏍󈝷򔿃󓲥𮄪𫘽񍢰𶳰񵏐󥫻񟆓򣴱񣤏򁤽񍙻񃪣򚏗󨴕􂕓󓵱󂜇񻌽񍬴򧬵򽏡󶍮񮙓񻺟𴒀􀢾󍰍򑽧󯯛󫉹񹱻򋶖򔅨󉲽󍘽󖚦񎯕󦚥󘾻󋴧𳐊񺆽󍊶𕨖񏯓󡫪󯈋􋴮񫨀򖢽󌷎􏭤󍯋󛽢󅫻􋴋򙞖󦪼󌩠񎮗񋯀󛂻󨷛󫱠񃩍󼶻񍤞񿭲𫯅󌡿򇖛𛮃񓈱𴞼񌁳򣾽󂯈󩔃󉾣𓮰󚍰򆘺񋹻𝯠򆏇󙏸򝫓󳲴󣔆򲀼񌹆𠐭񖏏󛈸󬶳𓳼𨈁󆼽񍈡򌇀󴏚󥁄𕀣򓴙񎼴񻸽񍐸񈵤󘏙󧷧򧈃򳵋򑗵񻀽񍢓𪸔򴏙󪚬󱋓񣷗􌂋񈔽񎇤󶬥󹏭󼣶󰕻󛹶񍵳󚊾󎊚󵐀𵯢󰎴𿅫񋷍󏃅򥚽󍰈񾫅𥯙󡗲񅍫񛶜񳢤򖮽󍤘󷏏󍯖󦖚񥛫򋵤𼙏󳖽󍌼􊗄􎯒󨉦񁖻񻴥𪤲𬞽󍜤󵗜𰯐󙅂𝛣𫳵򵼚񓰼󌱮񅄳򘯋󇿯񂿓񫳔𰀸󖾽󌁞򭈂󗮹󂟙󍛫𛲼򙰌󸘻񋲙񜗞򯏇󚸉𤒓򻴭󼋜􇔺񌽢򗣆󒏎󟨰򮙃󳴅􂰸𓐼񍇑񫓞󕏒󥫀󯤳񣴟򑇰񨼽񍒝򬂵񄏔󤥷𔋓񓶄򮺉󶼽񍧸􁖷𓏙󮯖񷈳󃸨񚮤􋴾񎘩񫑮󉯪󱭁򋟋󻸔󷐊󠺽󍣆񊽁𓯕󩚎񻫻򛴼񺂯󀞽󍡟󤩆󼯍󡰻󰡻񛱘񫚪󿲽󍊑򻽬򤯑󣆔񍮻𻴒򿻏󈚼󌱁򇓨򳯋󚕟􏺻𻰺񑮊񅺼󌤯񺯼󫮾󅳊𡨋񓭪􄳞󽠹󋭮󗄽󛎽󎡋󚼣񃱁󚙷󙰼񌛫􉠛򧏔󟼡𹷓󳲆񉘳󴜽񍏛񀘣𬏈󞮣񩷳򣳜𣊢󊤽񍀏򢜽󚏑󡋵򍮃󃴢񉃇򢤽񌽳𻙘񔏔󣚏񌒳𓶁񣗓򆬽񍖨󁡴򇏗󨀱𖄳􃶛򬈯񘌽񍊖񄀭򛏖󫸁򠾣񃷊𫁿󞰾󎟥񪤨󚯣󯓷򫹋򫸀󣡫򶎽󍶮󔷈󚯛󩿅𩓋򛶄򒹨򒚽󍬁􉪩𻯕󧒖􆘻󛵐񏎺񋂽󍫐񾣓񧯓󢭿􍻋𻵘𡪉񅎽󌻫󼀫񞯏󞋰񾡋󫳏򧅏񓚽󌤣󉿗󱯈󉡶񠥋񋱘򁭹𳢺󉔚󷔬񖎰󕮑󨘫񓰱𩈳񝼼񌬛𻟢򤏊󘤛󨚃󛲆򿗻𵘼񍀰񖕱򱏐󚸑񲷓񳳷𒫤򷬽񍋅𸣮𵏑󨑾􏏃󓶛񿎳𶀽񍡃񌼄򒏔󨶳󡭓񃵤񆇈󭈽񍢊󅎗򲏖󪱦񰻳󣷀󙇰񃀽񍾯𐅟򞏡󰠩񕙃𳹘񄬎򞚾󍬧𺍘𺯚󦬭񛝫񻶡򂓕󋾽󍑫񻛏򯯔󢬫񗮻􋴙🖛񻚽󌿦񦖋򍯑󞅤𤪻󻳹󤫁󛖼󌡢𜯯𨯏󐋕󟤋󛰷򿤲򽶼󌬞𧯒񐯅󒃑񃽳򋫬񃢜􀜻󋰔𗰙񹯀󐃩󠍣􃯊񉂶󩠼񌇐󞹒񂏌󃠊񘊫𣲒󄵲𲬼󍾈􂶡򺏊򫊬𦷋񃴒𶇵񝨼񌺦񳨄񕏐󐁮򢧓񣴋𨣍񓀼񍇊򿆍񭏒󤂡󣅃򳶜񕻝󝘽񍤔񗈞򅏒󩭆𹐃󃵎񄌉񺐽񍍴󩋒򋏖󨰸񫫳񃶏򟎹񧨽񍳲񳵫󌏣󻪿񁲳򻺚񁌥񐢾󎃍󒰐򥯝󫾞󋨫񋶮򲘨󳚽󍑭𝑭򼯘󢾸򭮻򋷟򅢰𧎽󍒶񶟯򤯒󣏲񍲋𻴙򛐪񫲽󍁱񵪡𯯒󛻢񜦋󛳘𡗡񮆽󌫖񢅵𿯒󚎂񖍻򣱅󎚒񔢼󋯿񢳆󯮼󋠨󶬳񛭵򗆣󃮼񌄧􋼀񧯀󁅒򎧫񳮲򃓱񠲻񌵦󲁚򎏂󈪍񇩓𳰓􁼆򉜼񍕑򀼴󜏋󢁄𯟃󳰤򚻄򧼼񍍴򊘤񳏐󠀁󀟳󓴔𪗮񄈽񍙭􊞈򬏓󡌼󔤣򳵔񪕭𩄽񍠄򻧌󞏜󭙯򷼃󳷤𧢒񜜾񎒿񇱩񢏲󫄠񟨫𛶌򐋡򠖽󍞫􀥨𼯖󦨆򩎻𛵥񫂶𦂽󍕒󥖰򬯔󤒜󴙻󫴽񊃞󨪽󍌉򅨴񀯒󢍜񒺻􋴝𤶘𱺽󍂠𛪁􍯐󟙋򰪻񫳟󦈢񹊼󌲂􍸼𘯋󚼗󹭫􋲟򡐡򘢼󌖥򅳞𲯄󒵾󶐻񋰏󭈀񤆻󋩃󡾻򀮷򳇳𥜛󃨁󇹉󒘺񋖯񸈈󐎺󌼽񟌳񃰁𬞏󂘼񌌟񜿰񰏄󕜏󶤳𣱲򛅓򎬼񌦚򳧍񋏊󛰋𢼃򓳉󻅶󞘼񌼨󆦛񴏏󠴲񌒣򳴖𯀧󐬽񍊈񉊒򄏓󣷡񞊳󳵎񲲀򷔽񍟷𞃐򖯬󰼒񶄻򫷁򛰝󴚽󍭟𨌁򛯝󝏒򌔋󫴻񜊟񶢽󍔐񺑆򀯒󣞩򕆛򋴨𝾣򱚽󌺺򧐫󘯔󠮃𬤫󫳑򢷎񜾼󌣈򞰣򺯈󓱡򟍃󫳝񑞋󎶼󍂦񋋪񢏐󗓋򙽣񫱚󤝪񮜺󊲳󃮳򤮰󧣧򅱳𻮒􃏑𶸺񍄨򢁔󄮻󉽍󛹳󃶡񲐈򘀼񌙒𒞸󒏈󧊶󪂳񳲦󩗭􍜼񌰙򂪶񱏌󟢵󸯣򓴣𙨧򯐽񌰶򚵵󹏐󡣓񝘣񓵣򽿊𚈼񍍎󣚁񛏓󟩸𱕣񃶄񩝋񎰽񍜘󼻏𥏛󪜢񚦓񣸂񝱩𺐾󎬹񞻵񅯢󱫈󋄻𫷐󋋒񍞽󍤙򐊠񒯙󦖁𣩻򋶀𗦨🞽󍙐򴅄򣯒󧲮󆉻򋵠񻥪򗪽󍊬񥨞󠯈󤌨񫤋򋴐𠳰󁲽󍁣򾾩򹯐󦄆򒺫򳲄򧶥􎲼󋸉𴓲󚯏󘈕𒒋򛰾򗳁򤀼󊴬񔕃񮯃󖁆󤙋𣨦񈕸񇦽񋚻󣪷򄏎󛍑񘳓󃳋󕂀򒎺񌬜𙫈򃏌󍨰󆊃󣲰󳧰򝸼񍁉񯍎񲏌󡉭󔇳𳳠𮽥𶨽񍂀𝋢񃏓󨃭󩆃􃲕񜜴𖰽񍓇󿘻򎏘󤏪󵲃򳶄򺏟򉬽񍩱񂭔𵏜󲕙򆷓񣽝򈮧򹾾󎘽򀪛󨯠󱂗𖡫𫷡󱣓󬊽󍰼񜂨񧯚󪶃򓤻򛶏򞛒󢒽󍜨󀾅򀯖󥕧󁄋񛵵񒉦򒚽󌾥󽾬򾯐󣆚򀺛򛵜􂯋򱺼󍆐󿼄򤯈󗴗񬫻񋴂󦯴󆺼󌨷򨻰𴯃󎖵𹑋󛱮򞔨񫲻󋂺򇐸􊯗󄚚󢀋񃱁򜕨󞔻󋍚򻳙򱏀󔙙򋬓򓰶󻣲𴜼񍃁𺺣󊏄󃇏񌗳𓱳󹊛򧠼񋓺񒾈񏏑󡀼򝊃􃴤򇥐񿌼񍌍񏧀񠏓󢿟򼐳􃶊򄻏򤰽񍘔󫢓򀏗󪞪򱿣󓷧􋁣򼨽񎃐󊔱򣏢󷨁񹩣󻶱򢞑񠚽󍢡񟔖񌯘󨇔񿬻󫵴񽂁󗂽󍘷򅾈􁯕󥌩񓿋򻵎񗡊􉢽󍐵􄷸񕯓󣒪򈳻񫴮𷊰񦆽󍆮𕧗񎯑󠚁󶠻񋳳󸼶򢺼󌷊󾜰򌯌󜔬򊥻񋲸򻈡񌶼󌧡񀶍񉯉󘙽򇴛𫱰񢨋񷦼󌎓񨾨򧯂󐴌𣩋󋯞򽦉񅆻󋐁򤌢򬮘󃢉򯘓񣭶򗂦󈔻񋬹񟺙󫏀󔍌𿪳𳱤򝄾􏐼񌨨󎡈𼏊󛪘𦳣𓳎󮡤󼌼񌽉󶁇򚏏󠑕򐜃𓴍𱌂񃌽񍉾𔆻󝏓󣒒󅎃󳵁񡇵𤴽񍗟񻻜󫏗󶜑񊏛򻹀𖂬񪶾󎁎񯵰𽯛󪰽򄲫𛴺򖢫򷪽󍢒򃩺򄯔󨗺󬾫򋵟򏢏󜦽󍨎󀥺󳯒󣕊𴩛򛴿𹜋󸢽񍂙񲁾򽯔󣓹􊅫򫳦󾺤󾆼󌽈󊢲񯯎󗄉󸄻𛲥򜤊񬪼󌢏񶻓󞯇󓣄򋺻𻳊򾴵򖖼󌄁𭂀󅮳򽨆󐦛󳰌񅜥򷔺񋑝񓉞񴮘󒍞𽴣􃲳󽷴񵌼񌸟򴫤󕏁󡆋𿟓𓳽𗫄𱘽񍆮𕯒󝏒󜆯񼎃󓴞񹅥󴬽񍀓𩆻񐏑󨜍𬆃񃶃򷳖𬴽񍝺񂹣󟏛󫢡򣘳𣸔𰼭񬄾񎖩򔜫𱯮󺄸򡈻󛺄񝍹𚪾󎍷񠝼󿯡󱇪񪩻𻷹󟶩񢒽󍸔򭄽񑯛󨸠􆩻񛶂񺮄𪖽󍗭󺨓򅯝󤫁𘪋𻴿񣽲񖞽󍊟񉦆񁯏󠝷񍻻򛳗􁈀𡊼󍀒󤢪󫏎󙞩񄍋񛱏𹕉󧢼󌂬𲚭󷯃󙂷𔔛򛯅񦔮𡾼󊷠񫩡򑮾󊧫򙙃𛰢𦊮񣜼񌘯󆊹󦏈󜏺󊡣񣲉󆺤𭨼񍐂𸎶򢏌󟐑񆬣򓵻🛥󑈽񌼜򅷫񢏒󢖐𬿃񓵫𝒧񾨽񍛀𵤳𗏕󨝱򾻣󣵺񫋀򝘽񍬲󡈤򘏟󯾓򤞓𓸳򍩠𞔾󎢙򠨒󏯠󭇭󽆛򻷃򥃊󼂽󍢵򂬁󑯚󦍪񡆋򻵦񬜃󍮽󍒡𿗡򜯖󤗻𧰻򻶇𯹻򇖽󍉓񲗑񐯑󛃝򒞛􋲛􋫦󫞼󋨊򋶍𐯍󛸤򊀋𫳁񆩕󬒼󌙼󤸆􇯄󏲧򱫳󛱨񪮙򏚼󋇲򃾝񮮶󈜂񗎫񫪒򖘄򫆼񌟌񷓭񕏑󑻑򜙳񳲶򛈿𾴼񌝈󯽾򎏉󜛴𕝃򣴄򼢏󧸼񍁆"
"񓬊򳏋󛋵𱤳𓴦񀸋񂔽񍊓򲚮񡏒󩻦󍀃򣵈󪢕􀄼񍗃󜉡𰏓󧮢󗼣򓵰򥴩􄴽񍧣򺗎𤏛󱭘𼨃񳺡𔅠𲪿󎤼񟰸𞯤󰶲󻀫񫹏󁾑򕒽󍩜󈜈򗯙󨜮񞑫𫵑񚯄񫆽󍟗􎩣𵯔󥁲򦲋񻵊򈍃񶾽󌹹𻌧𬯒󢮺򅥻󫴬𒚲𣊽󌿄󏃂򙯑󜩹򰄫𫴴𞞌񌢽󌈮񿕅𺎳󓐨󉫛񓰭񕼁𔆼󍌟򬽽񖯇󘼆򇒓򳪦󾽕𙜼񇑟򍖌𜏀󪟺󰙳񳱲򿳬󐈼񌙓򷎳򋏎󙮷񍟣񳲘򿺇򍄼񌺿󰿀𸏐󤨜򶢣𓴐🝱𓤼񍢋񚫔󷏔󡍂񤷳򓶂񠳛񵌽񍘊󏽙򷏘󨉑􄰃󳵘򧲏󝠽񎀞󴆌󍏡􀾋󊇳񫺃𰓘񐞾󍕸񍻡𑯝󪘼񕚛񋶉򜀰􆾽󍬥򙆓񑯚󦇨𦚫񋲴񝹩񋢽󍒅񎏝񾯘󢀽򉳋󋴪𜒕򄊽󌱖򓑪򛯁󟃇𽨛򋳝񤻨󷂽󌭛򄓞񋯋󚠔󞰛񫳎񳠠󭖼󊣨񙬽򟎷󔌂󴐻񫬋򴴰񤺻󋑷񈻸􀮝󘄸񻂳񛫊򦵘􅊻󌎜򺴆𠏀󚞗󶲳𳮚󅝰􅬼󌞴󫄇󇏔󛫯򏓓󃳄􃆲𰔼񍄋񎯜󭏐󠛠򴈃𓴆𤙺񛬽񌿆򟐀󚏒󟫺󫼣𳵨񽐰򩈽񍱎󛫝񭏒󨞪񈝣򓶜󎗁󝨽񍻍񓃁񡏦󲓃𴛋󫸨𕛆򌦾󍹡󧈸򻯜󨹗󵽛񛶎񭑤􉾽󍔕񜀥񭯖󥟞󘇛񋵬񝦣󍶽󍋮󏯬񳯕󢫢󉩋󫵨𧁭󁖽󍃤񉨃򎯕󢵢𶀛𫳨𓔋񠮽󌲇󏲥𧯉󘉹򼔛򛳀򄀣򺶼󌯩󃧎򥯀󊦃󐾫񫬮򁫁𺊼񌹭񩽴󫮰󕽹򛩳򣬶򗏔󂬺񌨰𗼉񧏌󚒄󳾓𓴒𑞯𚼽񍋭󄂹񥏁󠝞𴐣󃴠𺩔񵀽񍄎񮳑󍏑󣸎􉻳󃵁򡯗󅠽񍕱񧰫𡏕󥚪𳶳񓴻򨫳􌰽񍧝񻿒񾏜󬯄񅂃񃷼𬨽򲤾񎔆򮫊󟯨󱔖񪦛𫸼𥟓󈞾󍻩񭾬􍯡󬺺򻆻󋷅򂛥񓊽󍧊򯘦𩯙󫦛𐛻𫴳򍷽񼖽󍕲󬡽򯯔󦮇򦔫񫳰󢐴񗾻󍂦󺱀񘯔󊺐򜪳󫲶󘯤󄚼󍠋򬂶󽮭󓯁򓘫𫱵򣆶󔀻񌳱󨉄񿏉󑣯򕮣𳬇𫢊󮊼󍹕񀋳񬏉򠧤󊮫𓲊򥳖񗀼񌖓򸒕񇏇󈬀󐺣񣲣􈹯𸐺󌒯􉵳󬏐󙤶򼺃𣳺𜷁򔠽񍨗񠙦󢏒󡰹𲮓򳱫񠇮񋌽񍟞񤺫󧏚󥗮󕮳򳵕򚂎򵴽񍦳򤻗󊏚󯳳񈟃򃸭񬝕򦄾󎭧󺁘󁯥󱏩󫁻𫷴󫌸񾶽󍪋􍢾󾯛󫤃󱋋󋶄񸲁񬆽󍕮󋷞󠯖󥠆񑲫󋶆񤴼򘞽󍊿󩶹񎯖󤪷󁷻𛵆񛙲򷮽󍃎𓳼򢯎󠒯𛨻򛳄󋺕򶪼󌠆񤧶򵯂󨛸🁛򣬀􋅀񷴼󌅷򾓉􅮘󝌄񭫻񫳗𐭶񿎼񋧎𥮕􊏀󖹟𭻣񳳁񖈑򴬺񌜧󔲒񢏊󝑩򇌣𫥅􁆞񕔼񍂣򁏑򓏒󠵄𹕳񣲚񭯼􉐽񍘳𔦕񰏓󣥌񹩣񣴛񰱻𫀽񍚥񂮿񔏘󩣫򚟃򣶤򦼘󷨽񍳹񉈖򖏝󰁳󄋃􃹦𫯸񫮾󎃍𞻼󳯜󪤻󑸻󛶞򈱄񥚽󍡇򿏠񷯔󖛘󣽻􋴟󘍊􌲼񌿌򕬉󮯑󡪛𦊛񫶭󐒀򮞼󌿏񩸆𙯌󡿇񔯛񋳓𢄕񥦽󌵖򚇦񠮳󅛅𲋋򻱭񏧳񲮼񌆐򲕈󙯊󕠒𩁋𻰷𼒚𔎼񉋹򯳳񚯁󋂀򢛓񃰌𘵌񘸽񌛚񂱪񃏈󚸯򡋓򛴊𝄵򚰽񌯻󶒚󌏐󤋿󅼃𓳶󩨖񦀼񍅽󺤎􃯞󢃬󏯓󓶀񢒭򙬽񍐃򽌚󧏒󥐣򬄃𳵒񢕋򡠽񍢩􃁘򡏗󨯹񃾓𣶶򽷦𥬽񍮆񜪴󣏞󵍪𶪣򻼴𿶇򉒾󎂗񥔮󯯝󪹟󓦛񋷘򠪔򍎽󍛧𢭦񃯜󛸹򄶻񫵟󖰏𳘼󍌼𑒍󛯖󤎌󵗛􋵔𹀑񕢽󍅯𰍁񶯓󙚌󄦛󋳏𛱷󦲽󌝫򹞳򞯋󙡘򛙻򻰏󲛌񟂼󌑛񝊆򷯈󂻽𶷛򛮢𖜎񃂼󋠝󚃖򁏄󕷆󛺃򣳇񪲾𹰻񌨠񄒏󟏏󕍟񆒳󣳜􆖀򽼼񌱑𫉛񞏑󟣋񙿳򣲋󳱜񳤼񌣥򓔂𻏍󢕙򤄣򳶏򒚃󲸽񍁍񪸤􎏔󦌈𡐣򓵵򏳮񠠽񍡄񋇾򾏙󪡕񇮣󓷃󇽛𼸽񎆋𑧗򵏨󱲻󎽛򫷵󶍞򱂽󍦱򆪔𲯘󪃛񝿫􋶂򝵌񻾽󍖧󓼇񽯒󢤡􏾫񻴾𗚊󁦼󍊫𹷾𖯕󠑭󠗋𻴞􄬣𕊼󍡵󎰫򇯑󗹑􃆛𻲌񫯂񹞼񌙓󻓨򢏀󃤞􂹳𻯼򶹬񬨺񉘧􍚌򴎷󊤿𫀻񻱬񚬕񐆻񋳦񘨍𑏎󐪼񸐣񣲎򳡐򎤼񌬚񧸅𴏏󜱳񄠣󳳙𩛖󁈽񌢷𜗡𷏒󐞣񖵃𓴁𫳐򂴽񍑧򾦳򱏒󢻻🕃񃶁񊅍񷄽񍜋𧾞󛏒󦼀񏢳𳲒򩠥򻤽񍠦񏴫󒏖󨔡󝈓󳶣󐼍򳴽񍼉񃋷򆯫󰧍񀨛򋷤󢀛񙾽󍧏񏐪𗯘󧠏񍀻򫶧򖨖򪚽󍏞𲋲𕯖󡭭𫵋󋵡􅔆񠾼󍅶򔻪𴯊󟂊󰼛𛴢𵑳񁜻񍃃􃸮󊯍󐽉𚚣񻶄󷉝񟂼󌶛󊢮񤯊󒽶񅰛𻲱򔲓􁶼󋬚񛽂􍮾󕍿󁰋񛪿򩕠񦖻񋂟򥀬󵏂󗊉𢅓򣲯򊮝񝔼񌜎𫿱󌏋󜥁𽡃񳳨󬗿𫘼񌓽񏸝𚏐󡒉񝶳󣴵񓜫񦐽񌽱򼃮􈏋󤁣􀝳򳳄񟈦𗠽񍝽􎢠񅏗󧿿񔕓𳶗򜫂򳐽񍣾󳏤񞏙󭴅򇰣񓸏󳢀󙈾󎦤񋺻􁯢󮯧񯼫򛷰󝏔𔪽󍭜񛹗𵯜󨉞󦦛󛶃񸨒󅾽󍆟𑛻𒯙󢕴񧃫򻵄𴺤򶚽󍌹񥨲򠯑󜼝󎂫񋴲󪕌󣖼󌶫󟘼󔏓󥇋󱜻󻰷򯌱􆆼󌐤𼳉񫮼󟄡𸫋𻰪𴀶􀆺󌖊󔊮󗎛󈽣󼿳𛬜󫤔󖸻񌍮𞡄𘯇󖮞󋛳񓱬򭍀򞬼񌋼􀼇󏯇󟉶𗱣󃳕󿸖𖬼񍜅󛭊񹏑󣹕񷓳򣵭𽗵󽰽񍇞򾮿񤏓󙞌򬨓򳵬򋲽􋘽񍒷𭜾񓏔󪅁񅟃񣷁𘃅🰾񍷥𢽟𛏞󯯘򓁣󃹏𙈤󢊿󎛁𖤆𲯥󳨺򳥻󻸧󰵘􇢽󍧟􀮗􌯙󬯠𥇻󻵅񲃽𚂽󍗪򸝺񍯓󦷼􈷻􋳂𴸩𷺽󍋼񠕨󒯒󣊵񢯋󻴚𶋼𡒽󌲞񆃥򼯌򲟸񮶻񛴤񉄢򬐺󌣺􃝣𯯆󥭊󥟛񛱞󮋭🚻󍒲񏮌󻮸󟢺򇎋𓭍󤛧𤄼񋠰󾲍򢮽󎣥򛃃򓱧𕿠񒌽񌠓𠑳󢏍󚹵򕁣󓲲򘝐󼐼񍍝򌻋򹏐󠰦񯕓󓳐򒨳𓔽񌭪򶝠򡏘󨉻񟔣󓭅򁝄񽔽񍏉󌺞𾏖󢽫󇦣񣵖򫱇𻨽񍮈񈉆𹏠󴶧򍣳𫻚񊬴􄺾󎕬󅽐󂯡󲭘𰿻񛷪􈕞󳖽󍯡񾛱񇯚󩸻񡢫񻴳󅇅󛚼󋧘𷥢𞯒󧜩򣥻񋵓򑼗򮪽󍏩򎴞񧯓򣀾򉚋󛴿𕲭𴶽󌖉𻍁󋎪󙴨񴞛𛶟𒙖񨲽󍄁𦫲񑯊󟰛򏹫񛳖𧌾􋖼󌩴򴜕񱮾󒕡􅀃񻱭񨎖󖰺񋎐񡸬򙮲󐮗򭮓򓰮񫼴𑈼񌶖󠡓򣯏󓿘𝚳򃩒񀛼񛨽񍍈􂏝𥏒󒇓񽂃񳴜𳭍򁌽񍊺񍀔񩏔󣺔𒘳򳶆򄊜􊼽񍤂񠷚򦏘󯇿󝰃򓷓󷧺񞈽񍽦񤠞񰏨󸨠񃱋󻸩𒽥󍲾󍳙񡊡󘯚󩝏򰹻󫵲򌮭񩎽󍤝򹗽򲯘󦝎񌾫􋶎񹷼񞲽󍌰𑲢𡯔󥲕򵾫򛵗񅰯񙖽󍄟𭟕񧯑󚢄𴏻󛵫𘥒򹢽󌸡򗡈񈯍󘪖򺗫񫱰򟡦󜖼󌥺󄉊𬯃󕞭𗙓򛬪񚶐𔄻񌂏𽆚񔯉󖧵񾣓򃲫󻸺񊈼񌬯󞇿󅏎󠶛𤘓񣴾򣇆𰘼񍇒𤌂򞏒󢭆򙵃󳴂񏳕󺔽񌾺򤄘󂏘󣓠򺙣𳶁񴦬򥜽񍛭򒯧񩏖󩮄򱮃􃶘򝮃񗼽񍦙񪒹󿏛󯀜󽸓󓸕񖗡􌬾񎥢󌆕򥯭󸿴񾔛񋸼𷩊􅶾󎃕򣇕򀯟󩷴􌉋򻶛񨔎򱾽󍞉􎭚񐯖󦭶󧈻񻶀𷌱򁪽󍘯􏝻񃯔󦣵󦁛񫶓𷱀񄺽󍋽񠖣󢯑󠓔񢵋񋴖󺯘򁒼󌥪𵕆򣯍󒒃𩈻󋰹򌔥𑾼󌉽򹣐򨯉󖻻􃟫􋭫򞉧󙂼󌄶𶤉񂮽󔯹򆕣𫪲򦝠񃐼񌉮󲠐񖏄󗊸򞺃򃲘󃁔񲤼񍈕󠇤򤏈󜳈򱈣򳵇𗽭󗜽񍊵򋋃󌏔󤘈򧡣񓴵񝸑򔀽񍖵󗰚񬏔󥒘򤔳񣶂񲵐󠠽񍢜񘾗󬏜󯙓񩞣񣸶򽟶󹄾󎧅򰶟򟯧󱝉𖍋򋸐𕚪𽂾󍺉􋕦񽯜󪻮𘷻󻶠򀺔󝾽󍌳򰉌𵯖󦖝񆺛󛵙񞢕𥶽󍎠󶬐򙯓󥣈𸜻𻴦𹾨󬦽󍆀🻟𲯍󛹞񔗋񻴜󯺴󩊼󌪎񒷃񓯒󓳣򘨻񫲗𝭇򏮼󋋅􇶚򷯃󑉳􀢛򻭫񷠜񇊽󋬙񪹼􃏊󘿵󱺓񻰸򙎫򷠼񌡲񡅝񄏋󝊳󉙣򣳤􅧀򥰼񍁯󋦉񧏔󣆐󑁃񳴠񍥞𗸽񍀃󵼛򖏕󥵯󒽃󣵚򣛐􍴽񍛼񲢰𓏘󨺤񵥃󓶎󣆎𪌽񍮶󉠗󤏞󲉛󦀳𳺊𘗎󳒿󎀶󚜌񧯙󪋇󺽛󋵼𤝺𭒽󋵟󖰐񁯕󥌦񶎋𻵄򝣌􌾽󍐶򱗥񨯒󠯴񱠫󻴕񂎚񯪼󌹀򇀦􆯇󞥤󘁫󃱞󜼽󪊼󌮭򊯄񝯐󃭊򺝛񋲶񋸮񓂼󌮃񫗸􍯈󄎦􇕫򋯬卿󴐹󋾺󲟞񜎘򿂽񓌣񓰽򘗅򌈼񌔎􇥧񰏒󔉝򫠣𓮩𑸏𾐽񍑊񅚘𛏍󠜃򣕣򓭤񍎁􂐽񍀫𲧨񬏑󟈇񙥃󣳮𼭰󀌽񍞡𖔜񘏖󣗞󀥓񳵟򃁒𐀽񍔂󹎔󂏗󩱳񓰓򓶘򥢨🠽񍹚𓱋񛏝󵊄񫠓񻹿񮯄𜖾󍧜𠣽򰯝󧀩򆙫񛶴󒛓􏂼󍮈񲈻󶯖󡫣񖱻𫵅񧀑񨾽󍊬𕃯񠯓󣦔󂸋񫬡񙇥󃲽󌷲򀃆򇯈󖡪񟱛񓱈󽩀򈒼󌨜𳳖𜯐󘉪򜘋񋴎򕰮󞚼󌀧񂁤򱯅󈟅󭸫񫱉󘒝􀦹񌴜򄊽򐏓󉦿򌼳򣮯򻜚󎸼󍑡𔛑򔎹󈢱󟯓򳳄󯤑򟌼񌋙񻽀񚏈󘛹󧿳𣲐󸁭𚴼񍅻򙬵񻏔󩢙񴈃󃴢񛿷񱔽񍎁򯥹񱏓󢼜򾘣𳲶񁔶󳤽񍠿񺋅𩏗󪖏򧙣򣶕򝇁󤔽񍹨񯃄𪏡󳮋󇹋񋷂󠨋􋒽󍡿󎦚򙯕󦍨󊖋񻴙𘿈񖢽󌣶𙅇򙯑󡞀򘵋򛳴𲀼􆲽󍐎󓽆򣯐󡳯𦡛󓮟򸟑񥎼󌹀𰄾𞮽󤽌򸁻񻱂񾆣򮒽󌢊򫿻󅮿󚹴󨼋󻲁򽍢󴺻󍭁𔏪򾮽󈔋񼣻𣫢𪯔򴐽񌓚󬈗𴎭󑘕󣝓𣰮󦞭񁴼񌴉󡶦󑏄󣫸𱐃񣮗𓔓񂬼񌨷򛝳򜏋󞪄𤟓񃳿񤂅񪀼񌳎𻏂񱏖󢜰񬽣󓴨񝸼􋬽񍌜񪱆򇏓󦃤𑍣􃵋񔪪򓌽񍡔򤙚񹏘󩉀򶸳󃷎𸆟󟬾񎳞򨹐򖯞󍨈񹲫򋶮𫼷򥎽󍤺𤑌󭯘󧽅󬱛񛵮𿝁󎢽񌬨𣃸𴯕󙙲񥟛򛶄񱳹󞲽񍚘𙲼󂯊󓓵򕋣򫷎񎌼𬮽󍈇򸽤􃏐󎆞􁃻񫲭𤹭򰦼󌘎𱽪󤯍󥷍􂍣􋳳򘯟󃒼񌉔󑲙𢯞󫇱𤺓񳲱󸣟򬎻񋭽𺪫񴯉󠣫󳱫􃯙󕯔󽈺󍔳󠇪󆏈󚨯򙌳󓴗򟄇򨤽񌯃𒗠񠏌󔖿򂍫򣲞󄻢򪬽󌧠򧾹󗯍󎐰񐩋򣶑𑏗򣰾󌯦󶠠񁏓󧗚񾄳󳵓򼍜󬜼񌬇󞨄󴏖󣽟򥋳򣶠𺯉󟬾󎫠𫺮򖯤󰱢񠕻𛸕𘈧򶮾󍪟򏰉󩯙󨛟񘁋򛶉񶑈񬺽󍘅򚙑𛯑󤧚򗅋񋱎񧟨𷪽󍗲"
"𪌸񱯕󜚨󈨋󻴈򒍈󈆼󌳆񂩼򹯐󚈪񪗛𛪓񄽫򷼼󌻊򰇢𛯃󎞂󿶛𛯝󍂪󦎼񋱕𭂼򁯊󂀸𘚳򛩽󓃮񪸻񌉆񐖬𤏍󓬂𱀃񃱍򤦖𝤼񌆙򗏵𣯃󡪱󪖃򳲽􅆈񣸼񍅰𧯏󧏓󤫗򖙃򃱐򏉶򶨽񍋄򋜟􍏓󍲜𠏳񃵎񧧜򂌽񍋫򒆣󼏘󡰑󭇓񃵯𗪋򑀽񍫂񥾑򦏜󯬉񻏓􃸣񼘣􅞾󎒡񕴣󡯡󳅌񚇛򛸲𛅝򸆾󍸽𓖇󫯛󯐼𳠛񛶪򽚞񷞽󍝗󅌴񎯖󤳍󤥋򻴷򑰞񹞽󍅀𳐰񴯒󢤼󀲛򫵆񟧱󣒽󌡓𖪛򹮶󟰇򀒋𫱉󜬚𾒻󌹓𹧟󺯃󁻈𞌫󛰃􀳪󰾻󊴎󩊾򊮨󐨁񁍣񳯴𴣲󇈼񌗼򏵂򜏋󠈻򠝃񣲖󖫥󟠼񌵲񵍼󹏐󡃄񒫃󓴂򳂾𯄼񍉁򀁱󪏑󡦀🂃󃶌񣁔󻠽񍏓󦠦󞏕󤈙󊯓򣴍򫖽󭰽񍗑󐦧񱏖󪎓􊎃򳶪𔿩򋰾񎀍򊓯񍏤󸫔򀭃򫹁􋺓񥮽󍧓􈰲𾯘󣸨𦌛񫴊񮝐򪢽񍎐􋾽󻯚󦞠򐠫򋴺򬑼񄖽󍆸򲖭򙯑󠤑򐥫󋳫𨅃󘢽󌶚򧠓􄯁󊻵򞿫򋳔󙂥󲮼󌈇𓇧𱯆󓻅󸸛󋪞󏬃󖚻󌚡񼯖򪎺󀣇򣒫󓮨򍘂󤖻񊦌𹘘􆮳󄶭򢊛񋰃񈓮􍨼󋶮򨤧𓏈󘐖򱶣󓳻󁙩񇜼񌙧򹠢񞏋󑪑󕨳񓳞𡅓󚌽񍉩򨄣񍏐򥕁񩖳򃵀𸐍񊘽󌥶򥈳񑏒󤿉􊵳򣵀򌄛񪠽񍕏𹑋񤏕󨙻𙝃򣶣󀪅󏄽񍹱񞀿󅏪󺃥񕇋񫹚􀊠𧚽󍺕󉟅󥯜󭐦򸠛󫶫񾸛󷢽󍈺񀶋񹯗󩲨񧄻𛶡񼝿󧊽󍼱񠏣򬯛󬙔򧶋񫷒񙉆􁆽󍏤𩵆𷯓󢹬񽂫𛴏𦈌𲪽󌌰󡹪񅯍󬱫񂆋𫳣𦵋󹺽񋧝𣌞򝏋󐷳򮒫􋵞򮗖󅔻󌼑򔷮𡯃󜎏񽃣򓮘󘨫󉨻񌬌𘅈򾏇󔆮򿆃򣱬򿪾򝼽󌵒񛺚򓏉󕙑񀖃𫮉𭚵򃸽񍄋󒀟񅏘󣝨𑥳𓳖񡆏񉀽񍐆򄀽򂏒󦭒񙵳򓶔򈌲򋤽񍅻񂂧𖏙󪔵񒟃񃷒􍄺򄠽񎕸𧳲񗯧󭁚󄵻󫶳򷾈󂮽󍍃񰉃򃯘󤲸𥈫񋵧񬻏􁞽󍘦󹬥򇯐󟿑󻲻𻷧𢕯񴦽󍂞𺥡􀯊󞐺󅈛񻳈󘳛󲦼󌨻񦞫𜯄󘉃󦍛񋱴𝣭􈺽󌔙󘥴񵎻󐹜򣢛𛮂󰦇񭠻񌏟񺕦򸏐󉞥򋬃񃰝򴚘񌴼񌮸􍎪󊏈󛊈󄭣󓲸󌶘𗠻񌯸򀁵򋏒󖩂󧄓󃳪𫐝󄘽񍃯󫣱󓏖󠐸񆀳񃴵񅯭򦈽񍅀󈘘󍏔󣈜󛬣񳵋򛳌񆸽񍳘񈠺󂏗󨟸򸰓􃰊򓌠񱐽񍠞𳤂𯏙󨭘󿘃󓷒󮽋𻨽󎪓󚏉𸯥󱱂𲠋񛷯󲞋򯮽󍰝󷦲𞯘󨒖񱒋􋵹񉰇񈪾󍖛񞣊𸯓󣩙𤶻񫵞񜋐񺢽󍊰𪖼𢯒󡷜􄀋𫴂􄂔𖲼󌸽򜮵򎯐󠦟󉩋񛲍񲈑𣖼󌣛󭚸󸯅󒶞𱪫򻲳񘫨󷦼󋢓􈔳􄮯󃿪󻀣򓪏񋉔򸌻󎙈񕵩󂯈󐮮󭚓𣰨󃞥񾔼񍄃򊐣𔏐󟹮􋅃󃳱𛊇򍐽񌕂񬡓񓏑󚶢󂚃󃴼񗒬󨰽񊦸􃙡𞏗󨂐򷠃󃵥򃤃񵈽񍛲󉂖񕏙󪔓󘑃񣷃󞟹򀴽񎁆􊍙󏏠󳶼􃸃󃺊򝥔򼮾󎓀򚄸𔯡󯍈􌶫񫶺򲂔󾺽󍢘񐖊򵯘󦺁󧷋𻵞񡔥􀒽󍏫񡕪񃯗󢜯􍜛񻴆񉕄򦆽󍃙񬳖𖯐󠆰񑤻􋲋󯔓󏚼󌨯󕻁򑯑򻝺󛠋󻲇򆘥򜦼󌾄򔛮򀮼󐞱򻣣򻰔󃰪򤨺񌗞􂑩𢎱󘇕𚠃𻱄򛕅򆒺񋣒񄏜񖏁󞂫󫸃󳳆󹧙񭸼񌘧񖂈󦏒󞝅󠰃򃴹󴆧򗼼񍊠򱰔󎏔󢯅󳴳񣴠񫓄񶔽񍟆𜿠􋏙󦞀󾱣񃵦򚃮񮠽񍡸𯗙񇏘󩦇򴜳񣶿󔈄򸬽񍻯󳖩󇏠󴈧򸛃󻻜񹷤󠒾󎆴񰽲󪯟󫳞𣄻󫶰򌎼񵾽󍡃򉤿󃯓󣚎󶉫𻵏񡆳􎖽󍑥􍄔򄯙󣆛􇐛􋴩񎬈򧾽󍉾򇜣󷮻󞩦񇿫򻴖􅸻􊲼󍏪󞮦𘯃󙀕񉳫𫲜񫋟󵂼󌞚𶉅񸯅󗲩􁑃򫰟򑚭򇒼񋮎󱂣􉮚󚗀􇶛񓰊𘐿򍐼񋢽󓕎󖏁󚵄𛂣󃳈񶂁𐸼񌼝򻌜𼏒󠜄󾀃򃴐𔱵𒸽񍇆񋐋򉏐󢇐񍠣𳴭񐨈𝌽񍕄󻯯󓏒󥽸𯁃񓴬񵛻󃄽񍟃𶁤򀏙󩧡򐑳𳷍󝇿𼌽񎇇𙅌񟏦󷆩񡨫􋸫𽕅򍲾󎇓𹡣󞯝󭫩񱡻򻶶𺅆𸞽󍔛𓯀𬯘󩁡󎯫𛶡򃶥􌎽󍖸󻤹󶯑󡢫󠛛񫵹𣒠񔊽󌌓􉧴񝯏󟌝􇩫𫳠󼒙󁺼󌕽𦙎􆯉󘖃󄽻򋲗񲩪񐒽󊸡񡦜򎯄󈻞󏐣󳰴𨚙򘌻񋗏󘉜񹮾󅋞򰺓𳰨򃡑󰼼񌲤򒷙򿏊󚮆򣱣񓳡񀟍𞸽񌻪򦎤󰏐󤷌򹝓𓴠𲴝󇜽񍒣󖿘򡏔󣟍񰜣󃵚񳌸񂈽񍑪򘽛󖏐󩓧򀬃񓶛󘸏󹜽񍰁򫂆򩏞󰫏󧑣𳸠򐂯񴴾񏂔󡧇򏯥󳲬񬚫򫸴􆐜񵪽󍸄𐡯𱯟󮇥󒧫󋶤򏒶񁢽󍒭񛐸􍯙󧒫񺞋􋵣񣃖𜺽󍔡􇷟𥯙󨧊񺳫򫱝񴯵򵒽󌘲񧭋񏯘򼓛񮪓򓯹𐧍􎦽񋷕򣃭𝮼󍺿󱟛󫱌𼇀󧶻񋕾񷞗񣯅󆭭򥻣􃯕񔮹𙐼񌉂򱸖𕎽󜙅𮓃񃵚򮅬󥌼񌪤򾱄󹏋󠻄򓉳򃷉𑾡򆔽󊓩򃭝򘏍󩰐񞿓𳲔𳚢𥴽񍋸𰤅񹏚󣽐󮐃򣵺񛪫𜘽񍖱򣐉񞏓󪘛𝶣񣶇򑼉򏤽񍠂𓃥􄏜󯭴󳳃𣸂񖎢򝬾󏣽򑆆񊯭󸄪󗸫񫹉𤺙񲺾󎂣𓯺򑯝󪶃󅭫󫶯򜤘񸢽񋷆󹒌󇯔󨸕􁏫򻴲󋝉󐮽󍓃󂾜򻯑󡗣񏈛񫵀򓲎򏺽󌴻󳸈򀯑󜏊򘓻񛯨򼂊🂼󌚭򌢍𥯇󊀠򝹫𫱢󳐖򾰺󋨜򫗛𳯈󒶁𖙫򳴍󄡘򅢻񍓴򕦂󎏒󄁁򖷫򳱈򐇨󸠼񍥎񉫼𛏈󙦼󨤣􃲎󉓻󎤼񌭖󮽋𐏍󟭄򝏳𓴊󲀬󒴼񍎸򖔘󷏙󢿽򧊳󣶋󒟓󐼼񍞬񞏋𞏕󩟯򛫳𓵘򭚦򐨽񍫹󬠪񿏜󲅿򦽣񳹐򐑣򣺾󎔘𷣽􇯠󫇀񿌋򛶯򧕇񿪽󍜻񧓯򓯘󥃠𨵻𛵖𵧹󎆽󍑓𓟍񊯖󢞉󐅫򛵅𕺳񞪽󍌌񰻺𗯔󚳨𒷫񻴠񼠫񓆺󍅅󒻹𢯎󞔭𯎋𫲰󻽙𼪼󍪙񫶣򏯋󘈋󂕛􋱔󓆧󒢼󊿊󞘜󫮿󒚸򒂋񋭳𪓭󱴻񌈗󻈕𨎿󘄳􈎓𣱂󃈉򕬼񍈲񕝺𚏏󜑝񱰓󣳓󕠢񙘼񍆀򏯢󇏓󢩀𠵣󓴿񀳘𪠽񍏞􅏐񗏒󥹆𤋓󣶂񁜋񗄽񍧊𱧢򳏓󪴩𞮓򳷒󩱅񠄽񍾱󴫵񒏣󶨫񶅃񋹻𡫑󽮾󍳨󪜫󻯛󪑖􅝻򋷃򒘙񖖽󍝺񓆢񼯓󥦭񉖛󻴯𽈞𿂽󍏟򂍀񉯗󢃐񑑛𛴋󻤠񔒼󌹽񭆔𯯌󚟟𣽫󛴄𷄹󥖽󌓒𖘿󆯈󝎘󩼻򻭭󤊠󝊼󌃿񡛪򔯇󠐏􇹛𻰑󱧰񧺹񌣓󀷧󐎳󛛛𞐓󛴆􅆲󉘻񋒻󼅪󞏅󘐔󱗣􃲤񒱥񀈼񍡄󚙧𲏐󓤀񈶳򃳩𞇑񂔽񌽏󐸼𞏐󢶄񊶓򃵌􄯵򾈼񍏞𱯐󍏔󤢊񸙓󣴛񲁛񈜽񍚆񓈨𽏘󪁣󻄳򳷇𔚘󢐾񎑁򯌵𨏭􆐱􉰛򻺳񈛳򠒾󎀙󬏪𕯞󫁘񈒻󻶪򣾩𥒽󍚿𯹉񆯙󤄃򡘫􋵷񵡕𜮽󍕛󷃭񋯔󣱄񳦋񫴵񀢸󎮽󍖌󔂩򚯙󛚋򅇛󛳱𖉼񦚽󌽵򇧪󴯉󜰑񊔻񛱘󣉽󣶼󌙅󀁍𜯂󓐤󡥫􋮒󦇎򱚼񌪙󳧘𙏁򯹀񟠣񋳵𾤀𓂻󌥺󲄍󕎺󐶂򛔫򳰑򝾕񚬼񌐃󸅫򧏍󆕦򒭫򃲳󙖒򅘼񋱀􃰺񡏏󞰙򚄳𣳩𴎝𺄽񍜿󞥓𵏑󠷲򉭳𣶒񲂔𔀽񍖑񌽟򚏜󬡙񅤃򃷶𳧣𘐾񎘖򦣄󈯞󫌝񣧋󋶗򘬎󯊽󍠡񲥋󅯗󦱳󥂋󻵥񮔬򄺽󍕮𘶗𦯕󤨺򭭛񫵅񎸝򬊽󍊘𲫖􁯒󡮕򱌫򛴒𓐙󺂽󌽿񳍛򵯎󝪈󱼻󛳏󖡬󺚼󌭿󚤱󃯊󙽷𸟋񛲒򕠘𵾼󌠟񞬗􄯆󕕒񵠫񫰻𰈧򙚼󌃭򬟝񌮿󌵃򜰛񻮧򣛨򥲻󋇤􌲓򭮊󂔽󥰳񣮑󑢻񓨻񋻉󱘝񞏁󓷏񁴳񳱛򅷳𑈼񌢀𒆛􌏉󙠯񩘣񳲨󒿣􌈼񌹣񟤊𸏏󠜕񷿳󓴐𳮹򑜽񍊷򐴎򥏓󤒮񹢳񳵙򔺾񥨽󎫢𩈟򤯥󱥁񑾻񛷢򸛕񨆽󍦭𝢑𕯘󦑫󴜻􋵣򜽃󒺽󍏰󝻖򭯓󮳗񙣻󻴻𓘞􏪽󍔧󆎱򜯑󡏖񘚫󻳱󪻢򈾼󋸣󈥦񩯍󝋾󭸫󫯛򂅡񼂼󌛜𮱩򴯈󐝬󲄫񻮵𽞱𤲼󋠺𡻊󀎻󋛆𩒣󳱦򯜃񃤼󊭸󞔫񱏉󣿧𻉃􋯷򲛘󉼼񌠤񫳶񕏋󜴚󏶃󣲞󎩡󉬼񌣼򄶫𼏑󩖈􍠃򃴞񒌓񪰽񍆏𰥆񣏓󧈡𠅣􃵽򒛠򬠽񍛖򪵇𭏘󨱜񲆓񣶵󅯇񹠽񍻔񵂍󮏠󲸴򑕓󣹿񓽬񍲾󎋄󙄴񟯝󯁉򯒻𻶮󍘛񓦽󍪫𞚑񢯙󨆷񠕛򻷎𸳰񓞽󍢏󚙟񌯔󤀟𣒫𫴔𰽢󷒽󍳋󇁚𚯐󨩎񡹫񋴪񙤷󤼽󍉼񷇶񏏀󌚰󃍓􋳻󋖫𖶼󋕒򫀴𹎩󂀻󏯛󓮉񶴚򦖼񌵜񹝦󽎼󍷶񉂃򓰱𣶘򷘽󌭃򟼎򫏈󙯧𱳣𣲕󚒮󓄼񌮪𽏮𥏏󣐘񽩣򃱚󕵥𰸼񍇳󈀭򏏒󠙢񭂓򓷦񔠳󐌽񍞝󳆾򀏕󥌧񰴓𣶆򵬘򒜽񍗢񏽂񽏕󭫥񴁳񳷸􆛊𛤽񍿾󮑱򱏢󲟖𰘃𫻏򐲜񗊾󎊼𡅕𞯞󩹷󫿛򋶶򱞪𕒽󍥆􄶏񁯙󩷡񉟫𻵊񕟾񥂽󍓣򛡖񺯘󤗘󠘋𫴬񑣡񼾽󍇐󯱖𰯐󘯤󻥻񋴁򩼧󯎻󌱡񆑏񑯅󝵾󢹋񫲅򣙯򻚼󌠻򥪁󝯐󔴗󻺋󃦌񫆭𔂻񌢵󗌟󠏌󋟮񫃣𫬼󪍻򦈻񌇗򛙞𕎴󗛓򹍳󃳄򘬓󹀼񌤍𒭦𑏎󛦎򀂣񣳸󵺛󥬼񍌓򱈉𨏒󢾡񓁳󃴎񨀐𙬽񍕦􋽘񒏒󦻽𲗳񣵸񣝯󙄽񍢩񿂐򣏙󪎨򓍓򣷁󶞡󮈽񎏸򕥡𕏧󽂺򔂫򫹔𢆕󊆾󍶧򕃈𾯛󩢮󐿻򻶕񨌦󪺽󍛂𳖷񉯛󩇢𶐋򋶂񏶣𱾽󍎀򘋐񕯓󥶝񮾻򫵄𱖖󥺽󍄑񼱾񵯒󃕛򫞃񫳋󃅅𲬼󌨓󴷦󐯈󗫹򷇋􃯮򴄉񈤺󋤙򙅚𼮰󨼭񯬃񣱹򿗡􇮻񋸑󙸙񃎾򷠡󶍣𓲎򉦯񄈽񍤹򶷓󓏖󟉆󀀳񓳲𖕈𤸽񍎘𫗖󣏔󥫚򳋓􃴻񏥐🄽񍐠򉮷񖏕󤼸򳫣󓵨򖹈򙼽񍛁򆢲񴏘󨱙󴏣󃶊򯕲󱠽񍨾􁷃𻏛󭍌򯫳񃸓񀇍󢜾񎦍񕡚񩯶󹲅􏟛󋹇񅭝񤪾󎅸𬨭𔯠󮒥𼦋򛶰򖌶󩢽󍡆򭄱󥯘󧙄񖎋󛶅񗁱񙒽󍥞򒉸𛯓󣓝󥀻򻵂𸑪񸾽󍈰󙓘򋯑󙛻􁨫𻴈򽣯󷂼󍌑򾎰󭯏󜀐󟵻򋵏񒑠󿚼󌢇󕊅񧮾󪆪򴔛󋮏𺓰󪒼󊉁󃉺􌯍󋿑󞴳𓲾񄍬󯐼񌘟𻧌󡏒󞮅󧙳󃳟򲈑󊜼񌱒󧔓𨏅󟦉󌃃󃴻񃭚񓨽񍇀"
"𑛦򊎿󤴆󎡳𣴋񖨫򜬽񌧎񠨁󕏕󧞔󿫳򃶺󈙿󾬽񎀽񄩘񋏠󲓂򮬳񳸾򍽥𭴾󎤸򫤃񠯥󳈫𫎻񛸍󐎞񥞽󍥬󯕚򹯖󨘛􆵛󋵭򕰣򾒽󍈫񶯘𒯑󢖪𬎫񫴥򵱧􁢽󍉯𒀥򃯐󖉳򋋛𻱭𴤠򻒼󍈲𥊡𶯈󦮼󖟻񫴝𵓠񍺼󌃽񻋉򹮬󟖁񰎫򫲦𝿗򊰻񋶺𞖴񱎮򿯷󬇋󃰮򚩶򫴼񍂁񴳵𾏈󗆓𯒣򣴇󎐰񼐼񌮕􌎉񍯙󙛝񾷣󃳴񔠊􌰼񌱣񂂽񾏖󣢀􎫃񣴦𝪭񺈽񍿍𶿅򂏔󠽂񌆳򃶡𽲤𩐽񍨎𲃠󚏗󪼙񷤓󓴗򾻅򙬽񍭞񖚎񁏟󴅰󴝃񃺥򋆝򤒾󎍇򁊽􄯡󰛞􇺫𫷛򹯌򸶽󍥾򢷅񾯗󧅯󽓫󫵣򊞑񞶽󍑺򖇣𾯚󦋀󰗫򻴱􄟜򕲼󍉾󔜫𻯒󑙂񐝫򻴒𥭆𛪽󌺖󘟥􍯋󒸱񛰫𻴠񨚵򠪼񋾌񼮼󈮾󆙭򌭣𣫽񑊧򨌼񋈙񤲻󓯋󠻹񅌻𣲆𽨠񪔼񌫐𡾲󷏌󝓆񓒳񳵏𢃑󊔽񌼽𐚗񐏍󢑸􇇳𓴐򨫫󉴽񍇥񵈧񾏒󟓋񌔃󳵌󥆍񵜼񍜖񒇙󊏕󥴡𢽳򳵩򒏲𫨽񍩥񳥡󂏙󫄰𬽳𳷙󭔆󘀽񎁌􇿖򘏤󹔵𛆓󋺍񽿡󧞾󎈛񾻄󁯠󯓌񰕻􋷚񞞠񴦽󍧈򆼮􄯙󫂦𰦛𛵞򟶼򫢼󍘑𓅣񒯖󩓢󈛋𛵜𸰊󫺽󍁬𴒄񭯑󠍿򊿻񛱔񻲃򾒼󌬕򣒢򼯄󜵞􀛋𛲁񥥯򴺼󋿦񸖺󕯂󬱹󩏫򳮹򤣯􀾼񇳻򸠝򞯍󔙺𦬓󃰤񼬐񃴼񌀒񻚊󌏐󗈛򹋫􃱙𓚢𭔽񍒮󚹰򹏎󛹱󒀳𓵎򃧩򋨽񍂨󞟧󑏑󡋆򔺳󃴺񫲼񄌽񌭆𕓺𪏖󨊨𽔓􃶃򭭯񳸽񍤝𸋝𬏚󭧜󨬃𣷙𢚩򉘾񎚔𩰠񭏪􈆴󹺫󫺻񪔴򆲾󎆉𐰅󢯞󫅇󿯛􋶂򜾗󝢽󍛒񭟳󟯗󨫕񝦫􋵗񮎥񌊽󍏦򠬲󅯔󥬨򴉫𛴘񄓍󩊽󍂐󶽎󣯔󒬣򗅋𫴑򔹦񭚼󌫕􌦍󓯈󚝐𮅛𻴕񛾃򗶼󌴙񇑧򀎙󉚏򱻻󓳶򝤞󾮼񊘣򘗜󤎽󞅭󺟋󣰊𙜓򙬻񌠲򤉀򬏊󗒫𤺣򳳩󨳵򇬼񌮒񐯇򣏔󙼋𱡃𣳙󠓻򕜼񍀳񥖭􆏏󠹇􃠓񣴨񋈪󔠽񍠬󓶱򆏔󠙽󥋃𣳱񧟲񵰽񍔎󶝐𬏙󪣲򚼳򳷘𮻍򁌾񎡆󡵒񬯮󶌾󥾻񻸒𚡛􌮾󎎁󾟇򩯛󪢗󧏋󫶠򖎁󤎽󍛝񦿘󾯒󟷘𰠫񃰗񞣜󪂽󍒪󖌟򣯊󲮅􈅫񛴘򚅘򭞼󌪺񮎇򾯍󝻎򨝻􋴌򼹳򗺼񊷻󛍻򄮮󒳰򻹻򣭝𾺇󊞻󍏔򿼰񒏅󓶖􀴳򫮿򭷣𕰻񌋮𳮟򒮹󔏁𔴓򓲀󾽽󙜼񌨠񍂕򔎹󜸣𙝓񓲁򫂎󣼼񌷎󔉜򮏂󟋄𷐓񃴐󼝗𶄼񍓇𖒕񡏖󡣏򾙓󓵳񬹂򨄽񍓖񖒀󹏕󦸛󸧳𳵎򘧃񇬽񍦠𼏴񞏚󰂞񇛳򃸷򜆃򸠾󎮳򾒐󻯥󰦹񸋋񫷿󞿒񣆽󍪡򰄳򝯚󬕾񎊛𫷏򵆋򼊽󍚂򢄡񑯐󡚦񀮋򫵄𐏮𕢽󍊻򕽰󈯑󡎕򙬛񻴑𒀏󼎼󌬚񉳀󅯒󝝪􍗻󋲤򯄕񎂼󍋆𱞗򆯉󓃨񅅋񻳧󓯙񃠻󌍤􃝷񐯀󌩄󢾫񳬨񛟆񡂼󋆓򆑉񩏐󤏒񮹓󋭡󄄼򭀼񊹝𾓛𽏍󛆄񰇓𳳂󛨦񭰼񍅱򺖂򒏍󢒇򁷫򓳼򼉩󕴼񍂉󅃠󱏕󤱸򞜣􃵕񤀇򋸽񍖨񲧑񢏔󈋵򓧋򣶣􋀚񲌽񍺝񼺚𶏡󲉎򆄓󣹰󏹏󂊾󎓞𚳟򒯢󱑀𸆋󻸉󸦺𢂽󍯑󼽖𯯘󬅣𶶋򻶛򭙢󏢽󍆘􀹉𑯙󨍹񺠫򋳾𮯹𜊽󍁉􊌃󗯔󢐿񊹻󛴤񧴾򊪽󍀌򯼉𢯐󟘀񢙋𻳃񅔎󇚽󌲒񑀜򰮘󖶶󘛫񻲯򻵟񃦼󌇦𾿋򬯃󑦳𨢛󫯰𒫌󍄼󌌾񢂅𾮥󅣶񨰃􃮩􀅤򦸼񊔌򦱏򥏆󙼮󉐳󓱿򾡲󟸼񌹳𕯻񞏐󡅘󨶃󣴐𹍄𓰽񍊈󿣀񬏉󡧺𑾃򃵊񦰨󍨽񍅫𜕫􊏑󩺎񾡣𳶫󎟮󟜽񎀩𹬑􈏣󴬈󷡳𻻩򻦍󹂾󎈊񭾄󿯠󰖤󌣻𻷧򯶀􌺽󍟎񳵽󵯘󧮪󓠋󫶃𶀾񽦽󍗳񑪘򏯖󥿨񌯫񫴤𹢖񒎽󍜯𸃿󝯑󒍱󶛛󫴈󽰴񲾼󌴟񕹍򠯍󙋜󋦋󛲟񧙨􁺽󌴛𖇫𲏕󔿑񔈫󛰙𤃢򎺻󋥊񤁲񦮯򬩸󭤣񣯖󛆉򅤻񋶽𾨡𘮶󔱿񂅓򓳐󃀠򧼻񌢛󜧢󼏃󦇖򽿳򃳐󪥡􆈼񋾉𻜓񇏐󡐼򤉣񃴋𼒧󂠽񍞋𦮬􈏐󤿓񚑃𳲪񿷠񜔽񍤎󭢦󐏚󬹛󫻃󣷡𗱣🸾񎍷򹂧񻏧󳇢𧮻󋸛󗯧󻲽󍭂򅮯􃯗󩅯񑋫򫶋򣿓󼺽󍡦񊍩񘯔󥬒񛍛򋵔񼷅򱦽󍈫𴤆򰯑󡽛𝾛򛴠𒖥񞖽󍅠򳌓񇯎󣣴󱗻񻳬򆊈򑠼񊉞񅌳󸯃󓗌󂋛􋳈󱄢񑖻񋫫󖞑𐮸򢍎񱜛񣰗񤔭񧜼񋲊󇔇񷎹󓨼󚸃󣱗򄽣󭺺񌣼󾵏󤏎󝑿񄎳񃴦񰙧𓼼񍄻񈦌󃏎󛸻􋊓􃳙𘭝񔰽񍗝𻬱󍏒󥹪񒢳𣴴񊧎񶼽񍔺񾆘󣏕󤸟󺟃񃶀򦖟񀸽񍠞󲤸󞏖󨯕񈪣𳷼𕲔򶰾񎏪򫸎􈯫󴆒򖾻񫷞򰴯􀲽󍤂𭔁󊯔󨲠󒬋򋵚񜰜񬾽󍒬𤿖󌯐󡷻󰭻􋴬𔽋𯪽󌹓򤣄򠯘󞏿񘆫󋳐󷉛򮦼󌧆󜻅󼯊󡢟񾾻󛰔񬕩򯦼󌐨񖴴􈏔󒂗񑥫򫮷󾗓򵲼󌼴󃚻񥎺󐡭񖯓𓲋񋽿򑴼񋥔񒅾󲏃󣆪󂃣𓯜򃽊𭨼񌱕񻪏󲏉󞓹􄹳񓲈󸃔񖄼񋽨񋐛𘏐󖫤񱹃􃳻󧼃񴘼񍃔򍦬󊏑󡫰􂕣󓳀𮺹񙌽񍑛񲻣񵏕󦕖򕇓󳵯򋬷򝜽񍢭􃦅򼏚󮍲񇢓񣸄񥧻񖜾󎳇񵖅𳯩󷛚󱴛򛹞񄀻򈲾󎄽𠡐򏯡󰂩󼍋򋷧򩻍񯾽󍣺򷌕𒯖󠶢󃑻򛵃񱕠񒾽󍫗𯐦󢯔󤛻𥏛񋴿򘿃𵺽󍊈򬒖𷯑󠪬󄙻𻴒󆒶񆦼󌸇󺒠𮯕󛻹􈲻󛲊򿨢򰂼󌠎􂸇􇮽󂋳򾽋򃱿񞈺􋔺񋶯񉺎󷏀󗃢􏫃򃱯𷌌򆌼񌲆󼻥􈏌󝧨󜔃𣴪󡦑򑤼񍧯򠝁𔏐󢝀𡢳񃴚􏐱󡀼񍌞򬘝򟏓󤖕򁴓𳵷򁔄󷜽񍔡􉁶𭏙󨻍򴇓󣶱󶎴򑤽񎀍􀬨򹏢󶞟󰯃𳻃󠊎𦾽󍧩􋙓󻯘󨨧󂪋󫶂򐵰񰮽󍞔󱲗񌯖󦒑򳜛񻵠񭲂򤮽󍖂𷢞󓯕󤶟򯵫𻵇񔍙򹲽󍐉򞨮󞯓󣘶󭞛񻴬𮜰񒢽󍅧󨛝𧯐󠠛񷥻񻴄􊢼𰂼󌷏񍰧񇯋󚖝󡑫󻲔򖨵񷲼󌟏𸦹𻯆󓑸񥌫򫰐󿗲񜒻󋬵󵣍򍮷󃈢󦪛𛧩򟶻񭐺񋆃򔚞򨎹󎫩󬭳񳰥񖛕򥨼񌠗𩳴󂏉󙐇󸻃򓲥򻸆󻀼񌯁򠝰􇏌󝩈񍛣𓳪􋥰򭀼񍂕򯟲򬏑󢼤񩷳񓴹񑫃񉨽񍒡򫈬𡏕󦣋򾮓󫹃󅲬𗊽󍭮򺕲􏯚󪂁򞞻󻶨򁦹򜶽󍋜𣨵󩯓󤹊󲰋񛵆񜡘󴺽󍋻񈾩񎯐󡩙󞿛򋴩󗼾򨖽󍉠񢠕򥯊󐂦񳧛𫴡򩙎񾆼󌆱񕓗󽯄󞮖򼏻򋪼󞲰񻶼󌤎򟋂󠮻󊢢𤽛󻰉򗹺񴴼񌍶𗈫󤏐󐮍󝁳񓳍􆨙󧲽񌘨񂇕񫏉󠒌𮀣򓰬𧨒󸌽񌫣󓸜󘏚󣻤􌋣󳲢𸈽񼼽񌠋򗕀񣏑󡡫𭙓򳴸򭗏􄔽񍏕񆱧򺏓󩿰񐇣󓷲񨟬򕤽񍣙𞷮󈏛󨁨򥽣󳶓󗭈򧜽񍵤򾼝𫏡󳭱𞃋𻸌󄁨񺾽󍬂񜨛󣯚󡃮򌐫󋶇񸄮򒺽󍡀򳤬񩯒󧌵򉲛𛴎򎴗󕆽󍅉򼲢񁯏󠈚񶂋󫳞򘖡𾢼󌶦򂽌򛯊󚧈󥆻󻲇񎕞򦎻󋸚񂙐𣯂󋤵󻏋𛲟򉺱񝰼񋬺񷷃񺎺󚰒񃇃𓰇𼜨𔚽񉲢󖭐󛏍󗼵򏚃񳲊򴶎򠀼񍌇𳂳𻏌󙴘򋛳𓴶󰓨􃌼񍁄󦖩񟏏󢭸􄪓󣴋𰌳񩐽񍈑𝸐𑯋󧬧򬣓񃵁𥗔򾔽񍒋􊏟򶏑󥝊򰓳򃵗󌳗𳴼񍐯򘬿񎏙󩘸󶍓񓶠𜞽򿠾񎌱𽓅򾯪󸂢򌫋򫹙𣸢򡖾󎄝񍅈򶯠󭝖򦮫񫶽򫋏񞮽󍔦󝟚򏯘󧞢򑘫𛵯󝜱𽪽󍜨𢚪𻯕󣲋𺀻󛷈񆞪􄦽󍋊𜂔𮯒󫂏򿊫󋳩􎘼󁪼󌻊􄴘򳯌󜎈򄗛򻳁򾕝🶼󌥷򏪝򞯈󚳷񆕫򛲟𱉹󺾼󌥽򣻚񄮹󑵜􂱻𛰺󌝘󐤻󋢑򂹠򅏅󙞄򌨃󃱳󗤳񀔼񌦎𤷒󂏐󠑻򗝳𣴍𤉯񬜽񍃢󽹇𧏑󢝾񭆓򓴿񲢷󦀽񍞱򕅒򚏔󧷞񲱳𳵶򗐡𫨽񍬯󶫖𛏞󰂞򛙓󃸞򈫢򠬾󎠑𸰌􎯢󰾣󢖫򻸃󙶂󤲽󍹳򵈒񈯛󪯑򦒫𻶬򆨵𛖽󍓰󟞲򅯔󉇖򃄛𻴻񄉽󣊽󌿂𲩼󗮮󩺩񈕻𛴔񹋧򺪽󌢟󛓭񛯓󡖖􁕛𣭌􀈗󇦼󌦷򇣳􄯐󢫈󸯻󻲈򳾈𨶻񌰮𜯗󊮱󓛭𱼻񓬫󿲈򼄻󍊞󰨣򥏉󖙴񀍃񣯑򜔲􎼼񌾐󇂲򼏊󜌚򤐃󳳜󖐌𡐼񌵠򍊵򂎶󠌘󥝣򃴟󌼹򢜼񍁥󙥓򎏓󣌚𗇳𫭢񟪉󼸽񍠌𤶸𠏙󩞋󧏳򳶠󩄭󷬽񍦓򥓳􍏟󲈦򴸓𳹨󅞄𒒾󎛷󂑬𐯡󱂔𣳛򋷘󚱘󱦽󍶌񲦒󁯚󩼵󆦫󻶂񼴎󵺽󋿙󇪡򯯔󢹆󹕛𛵯𩑆񀦾󍑽򮿃򲯓󡚮𝳋󫴄𕝊𻎽񌒭󓯲򯯋󓔕🲛󋴉򦞺𯲼󌪺񼑂󚯂󐗛𨸳󛯦񞶼𶶽񋣝󃚞𤎨󌕿񨄓𓮳񭒰𓚻񋀇񬅪𜏄󔮪󬊃𣱸񄱁񵴼񌮱𧊼򕏐󗤒򫊳񣴊􄁭򛰼񍁆񤫺򵏈󤰗򽈳􃴻𼹧򼘽񍑫󄊸󹏓󤜨􂐃󃵑񪴣𵈽񍨅𦨢𫏘󨶎􂒣񣶤󌖈񵤽񎀟񏷶򆏠󳠢󏄣򛺐񊥪򫢾󎅘𒕸󘯝󭡰󻵻񻶔򗳊񙖽󍢖𵝒򟯘󦎐񎺋𫵸񞸲񼺽󍋛򇉮𳯕󦖗𗡋񻴙𖞼󘶽󍁳񺝢򘯍󝠍񀘋𻲰񅐙񷎼󌮽􈙴󻯇󐩄󱃫򋯙񕾄񒞼󌌅󩀒򐮳󕽯󤻻𳪄򮒍𝄻񋷴𘺝񾎽󍰨𺡳񳱱񷌝򀸼񌡈񖅨񦏉󚏬񇉓򣲒󒵑􌬼񍃼𻪁𻏏󠾴񣁳𳳺񃞍𐬽񌼾񺌬󢏖󤀌􌨣񓵗񬩬𣐽񍗁󒄊򵏗󧧶񙨓𓶓򞚵󏐽񍥛𭀱𪏙󬤖𹻣𣷽𤱾񳜾񎖇򟪶󄏥󰗀󧢋󛷋󥒹󭪽󍭥򱔡𯯘󜖬󯏳򫶵򻩈򞲻󌴾򓘖򾯞󥾳󧙋𓶂򼍅񓶽񌡜򵑟򆯔󛇲󀒫𻳭𐪆򼢾󍉋􆤧򪯘󯬨򑨛򛲐񨂌𭲽󍹬򞀞𤯏󩘶􊉫𫲴𝡩􍰽񌣨򯷫󾏕󞮫񐠋񛰰󤔦񋈼󍰃򖠹񫮻󊬆񮭫𓲴򯤨󛮽񍀢󘺏󫏕󧤙󋃓򓯯𨒡󘲼񌘝򐤣񤏐󨴹󉿛񳳮𘡏򭤽񌪾󟏳􌏋󝸦􁧣񓴫򗦛񛀻񍻑𓼼􈏑󪬟򭉃򣴞󦍋񜜽񍎒񾏽􃏚󩌜􉫣􃶃🈆񳤽񍰪𬃍򀯜󪥪󥹋𛶍򗚙󈢽󍡳񶌒𫯘󨱅񧙫򛵠򚚁𞾽󍛑򡣒򑯕󥋉𒅋򛵏񓊝򯖽󍐵󞮎𫯒󢗑񓧋񋴠𪤭񋢽󍍁"
"𛨵󏯑󠷽򑿋𛴁𚛜𓒽󍂨򜴞𵯏󙧏𑔻񋲶􆳥򳪼󌦶󶠛񴯈󘗻򥄫󋱹𜢟񔮼󌎄󛫑񱯁󑊀𞂻򛯻󖊖𼺻󋣎񄆋󯮴򮠹󽝋򃬮󱍰񍜻񋐝󀪧𞎰󌈪򘅃񓱮򒍷񭈼񌛝𱔄򗏌󝔐󼈳􃲵󣒳򛬼񌺻񪚭󾏐󠚁󕌓򓴃𯋠򉴽񍉬񨵆򱏓󤎖򚸳񃴿񏦨𩠽󍇖򣯷􀯖󢩫򁳓󳮃򧆐𴌼󌪲𙱳󁯘󛨁󑘫𛵓󎛈򗞽󍺕𨌌󜏍󈛃󥀋𫶂򋥬𒲽󌊳󏱲񙯒󩢖𤌫󛴒񔰯񣊼󍐘񟌥򆏙󧡆󪂋𫯃򟋥󅘽󍑸򬁿𺎼󩜹򡣋𓴠𱘪򁄽󍼖􆃉򓯇󯼮򰆳񻴰񩏞𚦼󌧓󸦦񓯙󇧒𚄳𓴸򤹺򸦼󌶅󑔻󚏓󩷮󧯋𣱞󱦸𰸺񍗻󯸕􇯔󭔾񭲫񫵥񳐉󒆼񍈸񋞉󟯒󜯟𼲳󋴯񪡻𣜽󍑪𦈻񅏓󧃬󯚳򻨮󽓌𵠼󌀲󡼽򰏌󫥩󞣛򓴠󋑺񅾽󌫓񜩢🏈󖜨򗬣𛶁󡟓򮖽񌵚񟨂𓏌󨍹򔕳󓶊󿸸򃄼󍌞򫦏񛏇󥧣񻽓񫲻򟎀񄒽󍤤𐀳񽯚󧗖󀨓󛦠򷑻𩞻󌿕񛻚񄏘󠟨󉋋󋴕𗾜󕴽񍁢󥃿򑏉󒫊񙩻󫵢񲑑򜾽񍋨󽏋񝯘󈞒𧫋򋶬񱒦񠶽󌪦񃙟򶯙󘳏𬙛񣯾󞓵򣜽󌷒󗍟𛏅󞶐񃶃򓶆򖿐񈖽󌂤󻣱󫯞󝾡𤴛󳫯󲕩򶼼󌹳󷟜񈯒󡀿񮣻󳯭񀝇񟚽񌪤򗣸񀏘󒥔񃮣񛴟𓉻򮸽񋽎򿮬󒯅󠣕񵟛󻶜󎩤󋖽󌹶𑀥𝏕󮘴𳹣􋸂􏾁򬴾󍪔񑮛񡯘󡻠󊚃򻱻򀿚񀊼󍩏򦭸𯏤󹔽񚖳󃰿򯖼󺈽񍟂󍝒𫏙󪪚񥗳񋲎𠠖򆦾񍈵񸕹񄏇󞞗󟹣𣸁򨥉󜚽󌌃񹼌񦏐󥏏򴑻𳶆񒫬򋚽񎄭񭕅򑯡󓉢􋈛󻵳󆑂𛢾񊱢𩜿􌯡󕻔󳇃񃹐􀊳󵒼󎵂򳰇񃏠󵩰񮔋񫸛򛛴񫊽󌓰򜯣󀏓󪂡𢍓󛲨񿰰𻸾󍺑񅀑񸏡󭐘񦢻󫷢񃼗񴐾񌂹󫊧􁏥󢇉󙤻񣷪򴥼񕼼񍶖𝸉󂯡󲲩񦱫𳴙򪝾򬀽񌷿򊮽񖏡󦊡򏷛񓷨򙪏򶜾󍙋󷡭󰯨󖷗𭪻񻹩񍠂󡀽񍡫򊇑𾯥򽠓񆉫򳺫򾌐񌀾󍖿􅙪󫯝󝧦񑘃򛶬󰗾򌪽񎏥𛊑񹯍󣺨󕥻򋶰󖍭򙄽񍏨𜏰󈯘󩲡𔁻򻶵􁺺𓺽񍮉񂃩󧯒󈪾󻨣񣶂򹞠󙨽󍗉𬣥񷯙󳻥񱽣𻶐򰿳򶀽񎖑򂚕􊏝󳱠򄞳񣰏񐸥򡂽󎡡򓍨󵯩󽞹򻒃񃱄򪠐񿖻󎃈󅊄񠏟󜟎𣞓󓶢󿧡󘠽񍒭񛵰򎯜󣂎񏵻𫶼񁏸򱦾󌽠򣌣񸯒󠎜󱹋𓶟򿏷𔸽󍯺򻪬𜯛󙵱𭯛񓸵򫣒󩄽󌸲󐸋𷯫󧃍񠀣󣸹򱶭􃆾󎊹􄑦񓯜󩏊󥘣򫺹󫪿󡞽񎘡𠵷𵏓󛦿񸣓𓶈󅻱򂦽񍯐󴰤񄏜󣱞񗠻򛺈򔉝򾆾󍊤󤱉񉏟󒂸񥻻񓸆񊆧򩢼󎒭򝐛󍏔󮉴񃕫􃷙𩊉𮆽󍈸򂪚񃏚󏖰򔗣򃳦򇊵󔮽󎤢󎸭􂯀󪒧򼐃𛺽󥿯𝞾񌟽󞫯󌯛󴪎󥄓񣭉􇺹󅂽񍱸򥐅𸏘󸈻𚬓񣶊𒬧󀸽񍝄򝶼򨯖󚘺񌓣򫵊󂷄󬜽󎊫󁁚𱏎󰞷񥛻򓹗򞊦񱜾񍍞󶐍􀯚󲬀򉅫􋺙􌦬񕨽񌈛񊍂󜎠󭔍󋽓񛶡󃵄񭤻񍝲񖀙񘯍󠘲󿇳󳸒򗦦񈊾񋵧𖥨𑯛󧚡󶝣񓱵񤿊򹞽󎢞𺖹򌏌󷤈򿘣򓶛򤧀򹼾󎁀󥺱񣏤󲢨􉅻򛷡󗵱򌔽󎘽񬽶򻏟󹜉𮾃𛶡𡷲󩘾񎇡󿠎𵯜󻓯󡝃󳸀󈳌􍾽񍫏𤅝򢏩󓶠񸻋򛶦򼬘𻴽󍯌򯪮򀏜󳌞򟀓􃶇򶶘𶾾󍂠󖧈󈏇󟕶𽎛򫺦𽜸󿀽񍿆󅻱𒏧󵪪󵳋󛱤򅥾𴖽󍑟󸾄󆯘󢓡󺔳򳸃񞭳󧒾󎡉񽥗򰯜󜐎󠜋𳴹򟱗􁶼񋔣󦐂􏯟󵨤򂂣􃻕񈬑󉶽񍻿򗄗𯏒󮓧𞇃󃶘𖣇𔠼󎔒򟺊󀏍󨱆򛒓񳵜򒷗󑤾󍂻󵿥􁮼󫧵򦤃𫴿񟰀񝄾񍐰򙙆񿯬󯘍𩛫󻵴򸣽󆒽񎠫󁳞򱯒󽛣򄂋󋵤𕮏𽘾񍊽񉩼򖯰󴒁󚾳𻺧𔈄𸪾󍟛󁋡𱏊򾰳򱾛󳵯򞝧𡆽񎩥򭰶󹯛󲗱𮊳񫷪򕍻񁺾񎢿򺬵󀯘󶼍񯂓󳲑񫄷󥔾񋩸󇒩򀯎󧼏򷴃󛺘󙆎𘞼񍿝񇗄𔯂󹠿򨚓󫻐򖉂𠰽񎩐򸓐񳯧󸚧󉏻􋴓򽷯񞂾񍔜󘽽󗏞󸍹󕩋󋺒󉤨𩴾񎴹񂶰񛯟󴊀𹲫󛶿񲢒𪞼󌙩󠃽󦏣󤝍󱱛񋳴􅶆󉈼񍻆󾿌𬯛󫌮󉻻𻷇𛚬𭂾󎔞󋲻󩏠󙠡񚺋򣲌𔰳񆬾񎂴󱸊򣏔󦩐񝐻񣹵󊡥򶾽񍬋񋢲𡏨󲹊򖟓򃹎򗟮󅾼󏄵򽊅󋯪󹣤񅁋񓻼򌉦񻬽񍛌󌽌𬯘󰼯񄨃󋲢󟕔񓚼񍸳󱴴򓏒󳖘򂒋𛶓𔃜򴞾󎄷󬙯󚏘󤪫𨔣󻶔󧵶𪐽񍨏𧵩𨯜󲢈󢚛𛵩󏯆󄼽󍝌𐷐𺯘󿟐񶋋𣵆򕣹󃨾񍝧󊔅򦯨󭸦🈋񳱑𤌖򟮿󎍓𸆙񋏨󦬿󌣓𳵚󘰘󻞻񌴸񩆮򻏣󶕻𐬳󫸌򾹼󋾾󎸎􏖭򝏘󵹕񏤳󫶴񃖜򬰾󎋲󞏁򑯨󥳤􁟃򫶜񐯢􍈾󍢝񟔋𵏖󖟤󞍃񛷜񗻇񧠽󍷰𖯲󏯭󦱓򤔃󃴪󳮙򈞾󏋢񉆣𯎻󛍶񘲋򓹇򶲏𲺾󎎂񑖹󨯌󨮛󋯣򣻅󚹽󦄽񍤸񌜯򃏚󪎄𸔛𓲹􁌈󓬼񎉋󵒟󢯐󠟄񱦛󫹶𩼀𯐿񍯉𖦠񤯅󣑜𭔫򫷿􁼓􄲽񍩖󍾛􆏟󡥯򖆣󳶿򨉳򈶽󍆛󇕘𬏜󔊷񌈛􃳏򟢐󆬾󎵥􈻽򵯙󪉩򯚻󓶑𳩚𐊽󎙭𜝘𗯭󦕥򤌻񳺧򥛫𖸽񎲞񍉒񧯤󸝋񒗃󫹆򼊍󥚾󎮩􇾵򚯣󰖹񣬣𣻝򰔉򮂽񎑄𞾻􇏤󲓚񣈋󳻞񓜱򎄾󎇀񷷱􇏛󼞞𛒣񃸂򺧉􃦽񍭁🥙񖯠󸝚𳠓󣹪󃺡󬸽󎻞򺟾򲯋󰐛𡞛񓴚󆆞󁎾񍬖󶤮𯏥󹗵򽌓􋹳𧐁󟦽󌔬񱃃򂯚󃗡𽩛񻶰򣌚񬗷򸈆󴏉򕲝񗌍𤈽򺯃򄂶󻓊񝞯󒌛񼰼񎶩󞺶𒜘񨃌򢤵𰦺󢆊񰐼񇘑𫴪򨝤𰤷򒘦񬜗󻮛򂫭𓙫𫭲񦝊򥔧󵗐󤷦񴹕򼮧􊉸𱠼򆋖󂄛񷧄򆑵񱰱򱞝񵑁𻱼򘌚𚙋𷘛񢟩񵋓񫲮񉾺𳐔򧜮􇰥򗢈𧢍񳭮𚝺񙫋󺊖򹭔󫜗𣩺򢯑񬷜󢫄񈊺򧥜𸊤󪰐𵈜񢌫󟯎󭻤򮗜󒈩󍒉񍸸𽛭񆣕򯙖񜱣񌈴񃫫𑱙󐶂󐞃󒫚𔆧򹆄򴄧𘖭𪊑󕨓񤚫򌊧𞼱񬫏񻓪򭚜򴲃𳊇􃡾򣁟𺍥󗍸𼢓򛏰𖭘􄩴󚱗󖉋񝨄񆠁񬲘򩴑𬷐񄴤񦌺󙏁񊹺񈁿󹅎򩦨𹅘󔡺󖇓񅏆򙛈󩇓𾓆󷭉󸮗󭖢򫴕𗶲񈠬񲠙񻏘񭄓󜮇򓉑񣬭󒝜𢠖󮓘𓭋󖿵󖣅𚴚򥃩𽲡𡵏񡞎񸜄𷯙󶜤􆋕񙩾򸊪󺛄񦖴󈡆򡒅񨕇񙥫򘟊𪌼󁭆񞚍򸚅󙔊񈓏󊽥񞔫򳲝󺪁򍿽򲠡򭢜󙡂𮼑􈴙󯬃򑰛񴥃񄨑󋈤𷤸򀃚򬠬򓷨񻃜𷒡󛍲񺪏񈭷􊂃򴘖󆏄󨉝񕨳󋛡򫙙񬅑򌑻񬇯򂺦񄺽񅶭򭨗𮊦򸵑󛞒񒙪񴭋򇠨󂷅񘨓𥹐򃀗򃕥𕹰򁽼񠵨񋘪󣹇𞔑𩛦񈽄򷎙񺈫򲒫𳃉򂻖񈶼󆱛񓇞񃛣𐆢󪎺򷡩󔲳𹙞𰳞񖖈􅹒򫃯𞴏򹇙񼯫񗐟񏫋񫩶󴚷𢪋򢬺󊶵󸈳󪎇򈴱󑍹񴕗񣫑񊨻񵺊񮠮󷷮􍴵򫴾񊕮󬬍򬖥󮒃򞍵񮾼򤬺񸥑񵭍󜿧񩌟򀑱𱓝񔗘񞈧򷉖󡢅𪛜񋕖𷅧򕻌񄻩󪵁󾞿󛬩󔉬󥽪򆇑󛛓𷉆󓦇􊔻󥕑񨗧󛺗󈶤򉔘򷯪򢌤񌅚𻌧񴓔񺠫򊤩󇲲򞝛񕲂򫗍񸒋񣭆󌆎󻸅򚳗𲪦󋻜񭈕򣚅󻌷𫱖󅶵򺿤񺭼𵉞񗍞󫊴󽒸򧇩𵖲󫘪򬕚󲶭򦡕򤵻򩻫񊝫񈯋񢐸񗚭񬕵𬍷𵣨󴥧󻭕񾒫񽄵򻫮򨪾򳨸񍕤󙶼񢪝񱖙𪇪񊜱񝣭𳥵󓺫󞣥񿢛򒻧󛧜𺨙󶐫񩉁򣀘񅓬󌬲񺠪򌒧󚖲񼦶󨶄𸞨򝮓񂊻󇔨򓻪񅛉󽙭񦴸𒁓𻊦񧛊򚦑𮨬󐞴󻒚񌲗𭖪򽴪𑃦򙑱򬑾󗤼񸵋򚷘𤐻񵍺򩇜󨡙򒄰𼬛񃠨񵰁𓊲񖇐𝃙󜦇򽼷񩶦򛴒󃬜򐲾󑰘񼸟򂈌󸅙𸳌󸈋񁨹𫕩򵣔򥍛󒂵񅦇򗍈򲔕󐫂򀉠󌃂􁉝񫝒𳵎󱖷񺷍򸌢񤙘򈯭򯔽𚳣󢖹󗲼򫤪𭩶򕎰񪞸񀮗𐬰򙬫𹰌𵍈񰗌򩟇򦀢򱗕󛹔򅺇񹂫򋯌򤋖𙲅󳓥󛴶򜞪񪌌𨰒􃒿󆬵񅈢𚍯򊂲񚠀򖜠󭩧򕐽󡅙򓉤𼐺򈵑󜒵󮇋𽔕񼊌𠡕𨝻򕷈򺃚򂬫񞋪񃣉񶨩𼜋󈬋篆𱚒𑌐񸊷󝜚𤝐򥒱򲭱򉲶𓮠󄡌󼧞󠙗󘯮򧍔񂘚񀬖𼵄𕯧񸨋󕜔񥓣󋞨󨷜򩓞𭭚󖦺򙕇򐦦𜙻򀰴󤥐򋤧򻨮񡆆򝳅𠴖񱕔򉽞񝄘𵣐󛸀򬀰򊱇󱡺󆊤򪊰񻣬󣴻𬯭񕩌򷊵󳀇񃲡򹚁񸝊񶰸񆠠𽩬񢙓󏾷򵦖񆩁񖣓򥠪򋱛𸴼񂠼𪜁񃱙󷦨򱻕󙲭􌹙񨯭򆜙󊃁򵏐𷏔򇳤𣗁𹲼񆪋񨎝󭆷󑲋󼆂󪮞񕰻󝝍򡁌󽤛𽎥񒑻𛭫󥺷󓵇򿨾񽧎󆨽󂓇񒤂񤑶򒎜򭭪󨒹󒒔򹩍񁳚󈨼򸲎򞅛󁣍𝒨򞢧𮟑񙝑􂹗񟁒񘸹󸆊𺒪𓳎򂃷񷀚󀊜󇨶񌄹𬎖򀦘󷤫򶒆󪳐񣦤񒆕󻜇񴠟񞺛񡛜󋾶񚎵򖳆𪾔󛫠󋌶󗌇󎈳򜄒𱅷򈒅𲵎󓰺󞦞򌆂󨐷򎺔𷺾󠲕򪻁򣁞񁉼󴠾򡆙򇓇󫭍񉞣򕄒󥤶򩍅򗓪󃧝𽪌󌠳򽢹󙄡󺛧󃹼񫄼򝊃񚧕󘹮󐌭󚑎񝑺򪝐񅉵񡅨𹜴񘑊󬜚𽆵񩄤񉥺󗓁󂅥𧦶󄙖󺳄򶔫񣧨𘭢񂆰󁕮󚮇񲢗򑌾󛴱񂐩𰽇񋴏𰝌򵰊񌢖𔎣򝰓񸇞򕖳򎳴񋉽񷁔𴦺񢝗񎰸򮝋񔣡񬮎󤴹󈆺򁮉򧺻򍑴򘧊󠚒򠄨񍉈񝋽򪆿􆓕𐋎󺳆󈍭󷶸𸮹󳰻򘩚򊦺񛲞񂺆򝈦𵡲񒹬󭴸򥳑񾇛󓈻񺫄򞑅򐘅𦰭󝂱𡰬𦒌򪹴򚧇򞷉󩵫󫰧󦯋󁻼񓕟󁢻񽺫񦞩󴗄򦻙򙘾󷓋𫈲񞏔󻢙𨪳𠇙񞦙󸍵𽼩𢊻󸶛򫐋𽈖񀝎󐰏򃀄󾲑򿩬󮋥򯸣󦯄񀮜򪚈򂚐𽀴𒗇񪠸򢑬𼚒񙉣󶳊𡨆𵟩𿚼󾴶򑏯𙫀򍍝󯆃𗒼󚰃󥗣򥵟񆍰򬍇򦢐󓆦񀶢򷡭𖱳򛑙񤘲򨫑𷣗񑨉󦼻񠱋􃦥򤡷񞡙򇆗𺺐󺌽𺏾񀯺񱚠󫾉򿝴򄁁𫥮򓮑񷥠𱱚𔰁񫜙󙆛򨢅򨯐񉝑򓵈󚙍񿖨􊣍󑠞󮩭򠛁񁆻󵨋󎡙񢁳񬫒𔗉𶃭򹷔𙆹񰙂񽩈𢄂󾦳󁡄򢄖񂗝𛁒󩇂򞓮򻦔󫟎򳢁􌎉򻃌󷒙򟴜𭦄򍮉򸐠󲬷򨳆"
"򶻒𜫖󙪮񭁮񸯃󋳕𜆒򈰀񢕈󁵲󨥁񗑇𱙰򀓭񢦫򜏙󪼕񂄃󮃥󌬩󠕉󼜵򎻢򄓭󪹁󚭋󭆤𤳉󨚸񗣚򽰶𶁇𹕑򔌍񕡚󢂖󦝻񠅅򖷦𪙮󡌆󱳴𪘕񉊦򼋦󏒴񊜆􆀖񴓪󕻂𴭣򖗈򆶴𓇝򪏌򗮐򸻙󁓅򸪚񸜺󳲁񄣉𢸶󟗩񣫦󩒾񲊌󤉜𯰡򔺠񲖏򆶮򓦵𑛪󨺴򫳍򙄛󝀐𝖃󂰑󄔺𱢤𷦲𐅀򺨂򛧀󝥎񞩐򇞙󷷐򣡮񇵨񴴤򭐪󫚃񪃢󗇤𞰿󱠙񫟚󡝀򁘱򭜓񍑽򲪐𥕤𨵙񂬱񎌩𝧔񇕫󝁜􎻾񖮞򣥻񑶟󧲗𸎦򨸱󫿶񽥆󶒓󞌫񚭲񈯬𔺰񸈩񬛦񚺝𻧚򚸋򾳠򺑚𠪇񠯅𶿙򾉇񝷫𮵝𾗮򚂙򽧾򇥮񫵊𦂴𱇮򙡨󦆳򩻗񍦂𩀣𩜵򩍥򕷒󍉨񨸑񽪜񸈮󥡜􏵶󆔣󩲫񛍜񕠂𼻭󖳌𖙒𮈝𶟯򊊈󁂕񘱯񿦹󜛵򪀘򽘜𲗝󘝊񌟋񾉤񳝹򐴰󫤈򪟙򿑢󑦣󝚎󬇡񸑘𛣥򥋬񮩀󮁇𛝦󷑢󯼇𰶪𣉥𹳙򧂄𸹎󃇞񕏂𼕎򕀖򹔍𩔜񪰋񛷚𾣽􉑽󣕴𧞫򜋄󍵹󑨬􌲁󍧊󤉊𭺓𻓼򳐱𒷊𪌱𨊱񊇊󚇬򧣞򁝒󰕆󠇛򈮆񁗜𷵽򌉹񁷹񌠕󪞞󽜬󱨕񌪮𳼴򢔙񒵵󬏓󱔓󙦼󧈻򳫖򵔺𫱝𝵽𖩠񝬫򸖌𣴻򈤔򅢲󣑫󗰙򬹧򴊙񛦐𥹨󈫘󃑭񹕏򠝽򼲛񽽥󻻞󙲊򼲄󼹛󨄰򀞒񻈶𵙕񣁺򂺔򉄮򩇇𕰦󤥽𪄻񓲞󉦛򞧢󳛔𠐬𤌀󤅗񽵵񙵱򩻂򈦧񨢇򶪋񵦕򸮈򦙵󋹧򜛍󼕶򜲻򨭸𹙻򻅙𸺃򪗁񻑌򤗘򶣧񌭕𠌍𗧡򲄮򊊝󢞖󘠾󥣛򪦋򶥻򧩥򥪗񸚅򋦨񧢩򻮤򹦙񺕺񶅦򪦲򰒳񊡥󇖢󨝗񺥚𞢼􂤋񿁨򫨡򖡵𽨙򽬶򅹸򸦆򥡺򖚚򨢈󇙨򩞸򵚙򪮗򚪻򥚧򳡱򧥹򻬠󔎷򸱵񵑺򩮩𭂾򙹜񒗑򥑻񋘷򗉻򅲣򸨥򪚩򧭗򈞗򅢪󊩕󊮅򅥘򪚚򅚚񢙹󈤹񡮨񧫔򄥄򚗆򅢃񫞪􍯑񯝿񚧢񪢄񫒨󣚕񒡫򚝪񦢅򆡼򧞖񕡛򖦈򇡺񩡘񼡸񷙵񕔙󗖉󉱊󔖕򷡼򃥚񶥺󮎖񟷜󵧘򝎕󈕥񵍦򈍉񪤶򥩹򺡪򘕨򫪗򸙘򪩘򋭖򸞊򇢩𨞉򛙆𶴪򕶜򼝘񫓉򺠸񗥌󷳳􆏾򝾣񴪣󪥤󖡄𷝋򇕭򊥺񹙸򩦉񪞩򇥷񥞛񹛋򧪙򘡸񘅸𧞤򙉫񸝍󆧋󪗄񥲙󵑬󽻙󂾓񦛟򳠻󔵛񫲖򕕦򺡕򗙷񺖇󇞹򖞖򫥪󋙷򨚘򦥷񥦷򴕱󃈖񛭍󭖘򦙧󈱴񵣆򥺴򄹹񚱔񧞘񸤷񷱭񥑻򈥝򨮶󈞕򺮨򸭷񧢘򉪉򈮦򙡗򶝸򑕙񇥤𹬣󆫈򆯔򸕌򹭽󗙫󘧄񃥝񗌳񙕙򍑸󳅹񋕅򗚛򇡺򪮧򆢪򘙹򇕦򕚚񷪋񹢶񷦈򇬕󋎋󫃼񓞅񪞈򮡛񻝪󤳆򚭖񂍈񨕴󕎚򘛔򌰢򫖖񶩖򙞦򹮚񹡸򉞨򪮅򺡪򦞧󗪦𥖛򋕊񆷕򬗐񷝗󜚅񹥧󆒴񞳋󗵖򥕃򬕕󴢅󓚣񶫄񷮏򧡨󊡥򆡫򗚶򵙦񩪩򥥶񵪈򨝚񖆄󝝪󡆻򺣄񧡣󉳚򵕺򴲂񔟞񓱭򳙗򔫄񤹋񦹆򎥪񧞚򆦨񻪇򷥷򇚖򺩹򈙹򉩕񸝻򅦥򚒑񚯆򒸡񤪉󕱨򊶗򈭈𮕅򈓈򼘾򪰩񈥈󧤮󋙝򹕸󊚕񶙖񸚗򗮇򘙥񧦪񖩵򺦩򖝸򁙈󆞦򂍵򷕎񩏉򥹜񦖦󤧜񞮅񎦣𷲻񉩾𽖈򼱫񚲸򅭥񷪇򥝧򫒖򅞊󚥸򥒉񹕨񹪦񧭖򧜗𴭨󍸼󾥴򇞓򴡎󪍄𼽚󕋴񍩩򭉧򺍽򉋉򴮌򆒌򧙝񻦫򸱙򫦵󈥛򹥪񪥔򧚕򉚌򆤼񼺲𻥺򊰻񧉜򁛊򙖹􄵽𱊬󵓭򍸏򄯗𷯁񸘭򧢉򚕘򘦶񔭉򋙺򵝹񧪸򖮴򓕙󌡥񢚆񤝫񇧒񌚜񅜬󗕒򧉙򍮦𼶍󜐬𯭒󤟍򁘫𻴻󥢨񑖷򖥴񘪄򨑆򘢧򷡸򸑕񈕙񗙕򨝻򹔶󲙴򋕦󒯎񊝦񺦆򗮌񼧛󭎶򃺻򛽔𶶷𹤗򷏝򩗋򕘛򈝈񦝺򶦇񦒙񹩶򦮣񶝷򊑫񙖤򵞧񆴵𿑄񧩊򧎥򧞈󉡜򪡊񌳛򒝎񪕌𷒝󙕗󌝲񌢔񹩧򹪘򷥷򊦊񶞘󄚩򕪛򛝤򵦆󅒗𵙩󓥽󬰳򶝺񗦳񲥹񗮩󘥷򟋃𾨧񼎕񷉺򔟄򵓓򧋆򺙵򧥙򅢘򦮪򙑖򺩉򕡹򵣇󉕗򇪇򜈻𲺴򌷎򦭛󙍘󓤸򩩷󊨝񉫲򓋍񼫄󢢡󉤷󗘳񸝸򪥪򶕩򵞨񧙻񖮃񸮊󄡫򚮆񶭥񻚉򙞣򬹃񚛍񨩔𸲵񚝇򞝛󹱢󼵹򼥼򡢩񺐹򻴷򘮧򘢉򉪘򷥕򙩷򔍧񼒗򋙬򈥙񸢚򪙻򢞵򒎺񭪾򅐶󔍷򧊕򣕩󱻝򦫌򽷍򊲘񙤦򸝵򶶘򛣇񷞇񴞨񺦅򆦉򗥔򻒥񩚸󌑹񪙻󗙷𵘵󚤬󘧝򆪖򪛇񨑲񾖬󗰝󬚌񕗎񘢭񒑺𴱻󤭥񹢆󊚸򅡖򉙷񔦗򔙈򸖤񶙷򹮴򶦕񉱵𼎈󭓪񵵖󕙼򶙕󛲷𦙙򌶤򍵧򽑤򙭵򤐤񉈢󆴺󊦊񘱺򧙙򘖦񧑖񧬶񸕷󄕦򥚨񩡹񴎼󚒼񵳃򽮝񖘶򸠧󆡜񢈲򩟝򤓚񸗥񃡗񄚓𹡒򕡼򵮧񗚛򘥶򊥘񕩖񶖘񶝷򚥔񷡷򍑸򶝴񑌬򍥍񦣓𹍖򋱦𫍼򜱒񃞊󪠳񛞤񚭕񉟈񼞘򩥨򫝪򶞙򥥫񹕩򩕘򻦨񄡷񩩺񷙩񴏕񍡪񍔕󦒧񈖈񧉒񼢩󡇓򊮪񵬥򣶨񖖶񅒴򨫌򗗉򪕇򕦩򸢔򅭩񘞇򩝤񕦇򗑈񩒪󕢥򇩔𩏬𷎓񷻓򓦣򣚣򭛙󝰗𫖛𷪜󧬼򤱕󌕒񻭋񙡧򸙶򕢈򆮈򗪇򄒚򅮆񪒗򚖅򥢔򦱕񽡸󣈥񛍸񪕞񬚕󹲆𬷈򫢸򥊕񧎆񔺗򖥹񣳜򅸫򘚦򸥦񗡖񸙬򷦇򷔴򈝙򗖕򤣇򉡇򧢛񇊭򝵓򍷃󢒦񶛆񩵝񢏌򆳓񣖤򜙂𼝝𻖵񘑍򪕨񦦖򆝙򚖘򥙪񄭉񇩶󄥵󘥤󉥗򝉊𠒬񤳁񉐵򉎄󶃉򯶷򐗡𸴄󏗩񗈸򗔀󕎥񪿭󎞹𹢂򳩎򚄴򤤹򢨞󌊥򱬢𴤓򾶹󒵥򵮺񽍷󀰦񴂌󔕑􇭭󮕱򘌵񼚓󻛒򬫤򦲈򘦜񅕒񥖕󃴖򁙱򖲢򎂣򓇙񠚐𞲂𛨪𺘒񀹇񑹛𼑣򲀲󊍽𺰱􄘦󶇂򢍵򜸡𡵗󍑪𧻧񱃊󧹀󩫩񎣔󹏂𳌨󉚋򪛈񭻇񈓕񔱅񒡺󕆫񑐶񐴌𣇤񝺔󞺃𫜛󮕂𴧌񵽥𩑇򋥶񩮩𴭼򬵃𨔩񶤡󕌬󣰘𚶚󬓪򽙵򢐜򕮔򼡢󽿹𜢒򄐋󕄓񱐥󯨞󱪈񩤆𝥤󛶫󓉹􏟵𜏌𹹒񩡱𻖊񗖓𹷫󃙄񱱰𻑋񈟞򭔩𹻌򎷁𭦯󋎰񷝬񝊂􍴕󼹛󉓇󢓒𺷀󬙱􈍂󡲹񤇙󭊪򒳎񉡥񂕆𑜢񸰬󬬝󒙰򴏆𽪸󳓉󼘡𙦱򱌑򋴸󲅒󻻒𔟽󖡚򩳈򝱻񈺖󥬈򗗭󤍥򦶫𺷁󍄗񛛍𮍡񝡮󘖤򚓇󣩢󣢳󐕥򻿩󔜉𓆙󠃬󬘪򕘻𺣂񗯙򧜿򷍖󔞑󉣯󀙅򒵇󅮒񈈜򘏜𢨝𼂽񸖍򒬧𨠲񈒩𷱡񮅭򠦛񀡖󛩰𔩳򎸵񑤜𝒂񋳇񷯃󇊵󕣕󌐛󅣞󝿙󱑄𩕳򹓗𲐍򘶣𪸆󭳉𪥝󬸺𡃭󹹭𑆓󭡊𝸹𨐕󄳤򶭄򸞓󗛹󌈪򺫔򉖪󉺣𯕥񖺮󓜮𗘼󍞮򱒪󨊶񮤨򪲶󬇭򝪫򽭮𴪾񶂺󄻆񾩯􄸀񮸘򹐴󨭢󎡢󠎢󣹚󉑴񌰸󐗸񦢺򧑛󓭰󇪹񗛁󥬲񇌆𷪳򉁱𣱨󋆵񸖼򻢻򍍛𥆻󌞮򵞶󄥇󨬾򁶶񢱠򜮞󎫗󨭖򐢀𭅺󢕻񂘭𞟖򇒅񛙬񨏜򜙭󨅌󲵍󭝧򴦃񓵽񕅸󫎩򷀞򍴊󑊨񷍭򭷬򴙞𜿮𦴕󼘻𗙼򡯔򃘞𦯔񄥣񱤖𳝁񹜸𩙑񸢜󺛊󗩹򰪴񹗑𸪺񻊎񥲙򍃗񨐻󏔅𷗄󓻢򢌭񉖞񧺄񣰈񈒑󠄫򭔫򍙮񺱑󵗀򗪛񋮣󉍷򳼸򰦖򉰘񒣗񊖕򬗺󶰠𾹐񍄙򰆊򁱫񌷲򖫐񷹈𤬮𸹅򇀲𦖀򨡫𧕫򮵉󆵔򌩢񞑘񔷄𔚦𫚕󕽎򺔷򮭼򺖤񩵕󭊑򿳫򳮝󉕠򐃻񝈒񊓁򲏙򝲣񅭞򌮹󖋊󤯖󬷄񘴘󀨶򆤰񛞄󆦸񡰹󊐩񚕩򙉥񚖴𑀠򁇲󯼏𨢦󦛉򩴻򧪖򅖖󆡥񪞈򗚕򩚗񫢸򖕸򩡉񖦙򔥈򴚘񘪵𽢷񙰻񫪴򌎋󗖃񲫈𽁐񢚱󗐣񦱉󝢚󄭽񷥔񹖉񺩛򥢗򧝹򺩶򉪘񛙩󉦩񦢈򧡊򥡆󗥺󻄦񴪪򋞦򤚳󆲖󁬼󧃠𢸧񛭔񺎝񼯈񫲴񸝪򶦉򕦉򘩘򩭶񶪘򙞋󛖆򈩵񚢊񘞊񸢈𦝗򥻃󉦋񺝧񪣗󙱼󺰣󨛁򫋣򇟈񻒔򉖶񙖘񷢍򪢊񶡙񸢛򗥪򚚊򖞘򖮗񹙺򷒨򨑘򸢩򼉖򬘾񶝪󷎵񬗉󒚩󒷛󴲅򨞴򅩖󤟉񜍖򩑥񺚘񺢚򈞉񹢉򈙙񸚦񧝕򈡪򆖘񵥵񛝤񤭦񝗊񥞸󄭺󅱤򈭗򽨳򜙝򼬽󔛆񪠹򸶘񶖃򨟃򷦇񷖙򩖦񹦘󉥵񶞆򇚉򊚇񺙵򄙘󆍺󓡅񶓅񹍧򄱙򷞈񃦇𴻔񔙫󆖔񉕶󅒩󤕻󣥖򅪨򖦉򙪆򥥷򇖗򵮨򪞈򸡗򨞇񸞚򫑇󚪃󙬥󖥦񦚴򔥭񙭔񞌺򝉙򵥗񙕶򶒘򤭄򷑉򸖦񻞊򇦈򧡩򇦊򶢖򧩹񸢪򘝷񺥘񇚕񳢨󹯈򼶳󇲌󋙸񘢉񊒻򆍗򘔲򤕝򄛃񇭺򦘹󅥒񶩫񷢩򙦉򩩚򵥧򇩷󅪛򥚪򨢇򖚹򺑥󍝅󄲄񝣎󈕛򘲃󉥖񨞪񔑴󜥵󔥤򦦆񊖛󕲸򉩖򙞇򈚦񪙹򗪩񷥨񻖈򹮫򙝦󊦖񷢉񘪄󓳅񮬼򧓇򆭥򇩥񷲹󜮪򙕕򅧉򶭆򪡘󦍤񵰳񹫊򨢆򖢧򘚗򉢚񩞇򇦧񶪛򊚚򚩹򴡙󖖺񓤹󙯙򖞦򊎩򻢤򥢜񜏎󄞖񆕶񈢚񊕪򓲖󫙅󆢗򩦨񥦉󉢨򘝶򗚧󉡹򫞚񸦪񷚚򋭇󆭵񚨹򋩫󕝨󄞤񧪙񳞦񼏛򔕙򶕵񨭷񵑣򄭝򖖅񸭩򧢦򶖦󈪖򕝧񸢖򻭵򘚆򚑘񘙺򇪫񴱦򛑇񵒷󄥘򹞷򇎖񄈤򪪳򩕤򫙄񓚵󫝄񥑫񦦂򥢉󉢈򶦅򇦙򧮈񷝦򘪨񺢥򊦷򨑦񫦘򺰼󔠺򘡙󙍋򪪧𺕴򨈣񚙧񓝘򷡶󂑅򔵦񴥓񩕫򛝹򷪩򊪇򘭶񵚚򧡗򷦫򸚗񶞈򸙔񬡙򽕌񫩉񊪕򈍹򆪄󔲳򹒲򇡚򇐹򊯆򘬫򄢼񹢩򨖆򨢶򇥹񷑸󊪘񗚈򻝈򚭪򶦘󼵹򢾶𑸣򎧎𐦨𳲄񶉰򊉋񊩾􈢝򥏟񅵖󕝈򢺃󼨵񣞮󍄀󉷞󝄚񡈵򨩸򻞝󤁛󼐴󙵀񅗁򲲢𨚱􈓊𔨽𶔗򨑜񖬕񧰽𨳤򬭽󜩜񳻈񩮷󾷽󅄢򩍔𞘱𦪰󹻃񣉽񀟡񢔔򪉱򇯇򈡋򲨵񣢑󥦅񡗧󦴭𨈉򽗞򃄆󌚟򺢒󝹕󘆭󰫙򱳜𙤾󁞨𷢡򔍔󹁎󚷠𻸂򞲒𣪬򵂞󀸜񕬣񐽇򈉚󣲬񩩴󜋛󞳚󶝇𪪅󊎂󳥔𮯌򮺞󡉱򊋔񭃆񧌫񴚴󆘞𠘭񆵪򨲄򌊤𮸽񭫥󞗆𯗟󉍾󐛧򼏊𽜇񤁕󻻷󋎘󹤫򬛦􁂡󽕦𓈴񰖓𡪞򴙒󤁜󵩁󰯕򴋂򉰦𗺭򇩜񹀣򫳣󢃖󻕽񈮴򱥨񻵿񜎲򠮇𮔧򨖔󸺪󐊃򡌷𡸽򃎮󮓁񂬍񋐌"
"𙋎󤥜񴀘󇍥󍙓񊧅򺲴󚠷𜛨񀤦󚶭񑂣󼊬󵔥񕙩󵑮󔟦񒱍𢇬𩱦𚠦󳂾򰌘󣧣򳄥𵑙򈘎󳐗񱈕🠓򹳦󷌔󗄗󷖈򼹌񨛋񾛄񵲢򻸎󸗇񌶳򇅙󮅿󭷉󂳤񛎳󇭙񨮴󍘈󎤷𥢗𮉃򶎇񃞢󠪊󀊎񜗺񋖁򞴜񃂠𽇣󒚟𽬤𔱮򿼓򬷠󺹺󏱠򇒎򛎙򧉲񦏀󀀭󷮄𰄊򪁅񘖦򽧛󝫕𲐭󍠻󽗚󪪠𤱾𛒗󏥢񪗭𠇱򡨜􂩬𪔚򬆍򳍮򞎭񕮲󅻂񬂬𜕀𢴙񁕄񝦵𐒵𕂒󭒆񸷣򸢍򧋜󐳊󭁻񤷐𳚲󞷧󸖳򶁲򟿜𴑍򹝥򧘂񢔻򚃡񸱇󐘎񫂂󍧩󁅧󠶉𩤛󻑋򠜎񼅥򙴦񱲍򙊣񂙎󇟖󮊲󳦔󉃞򕹋񫏉򻪩󀺥񮲜򒨣򓤦񶕛󾃉򂦳󥓕򸴃򊥉񽤛󜢮𺰧󶦌񴢱𖝰󿺍񫟟򼨷񖚐񖦸󢸧񗀤󔩓򵄒񽢭󦠼񒛄񁫀񬳜󋐎󋨵𠆘𻥬󍫗󱘁󤻿𿠰􋬄𐷭󞤩񟎅򭞝󲒚𻅖񭻔򥞰򪷶𺘊񞣍񳮼򶑺򝫣𶑚󺱠󻢆󕙁𪈠򇥨񢮝󹘣򉈕񯪔񡼾󛨱񩙽򕂓񣠵񓡆򦥁󨶔񗶾򫲪󹡳񒂶񽉝񹺪񮵬򠹓򬆺󽠃񩳪񵇫񇯒𰀾􀻵񏎀򧒦󔄭񓗬򋕹𶪫󦼿󶼆𚫒򶉳󰟇򃖛򢸞񪝼𑧘𑴋𽅍󬝉𙮒򌊞񂆁򹙵𔹌󾙢𕦌󷠊򣹠𷕀񢖭𑐛󼱌񘵡񇖏򈺘򋹊񥢈򂻞𬼦񫻄򜅖򈲥󠖶򬩧򝫣򋎍󳏨񳫗𵣅򭲊򕷖񜃡𓊞󅔣𩢅𩗐󊴴񎬹񌹅󵒦𜹛󆈐񕦼񐋫񹏍𾉬󣖊񫸼𗈆𽎰󰘰𧥑񑤆󓣣𶑣󋱬󷄠󌜬󚁫󅈺󊨌򝏏󄔼󝛉󙬾񈽌󞨦𢈶񴨭񡲐󓧅󛈸򀦭򅥥񬮝򲘗򘇄򭈗񭲣𢸉򓌪򍛗󁯖󙺜𗜁󞏁󭠴񡩀󥇕򞄎򓲟󞐃󬃮񍔕򅌣򍁻𩠔񵦱򩢔򾒙񔁵򭓪򇘢򜷻񆻘󾺮󘉻𽊅񣗪򹴣񂏔􀔟񷶟󮷞񜞋񠺢𚀋󰠚򹛦񽝂񐯮󞘀򳄨򐬖񭃤򦕁񁲍򥾑񜔪򞅢򺲵򴳐𭽙򜑈񿎱󏌖򥥵񩛃󮃧󳝅񒳓񢔬񹡫񪋋򻴖𘲃󜣜𕱑𛞰𲨗󙘢𓡎𫻵𶺓󦪊󨥫򨟁󬁢󀲧󊑘𶯶񨮿񚠪񽕭򏩲񊗝񖛄񋋛𜍼𱉫񕚧񢟈񺎡򧈽󝰡𹶼󾚢򝑯򝂽􎏖𳣙󷡞󿍧񽱫򒌁􏰵󧆪񘾨򘬿򪴱񭿪󾬥󠊢񾠚򗮨𚆣񔎵񡉓򇢔򪢷򅶈񼪵򲷁󉢺򂽼򦀐񇙖񙳶񒨰񍛣𓡋𔔡򿶪񖙯񙊔𬍚񮬊񧭦󃛝񇈣󔏌󌛃򃨑򌘘𹷒񁊚𺭿򦶄󩠁񵗩򘅳񸫭󻁄񗋞񶈓󔃥򹆣󺱙󄟕򇫫񹳜񾂜𐚾𧞣򁭛𭂛󪀐򨖝󍥰񎱤􇍞󖉶񻥓󎦇𶦘𳳃򙽛񂤶񔊱󺾼󐦃񿳬񰦏𶄳񬰆򵊋𬕧𶬧񫝢𝘃𒷕򰤾񚍗񧴣򼇈󻙫񊔖񱦆񸂤򶬼𛉢𤰏򿴇󉟲񗦃󦓁󬑗󊺼򤭮񘬎򦡄񰵴𜦫󛴁򗹎󉉅񠔲𫝨𙩔𼄖򪕾󳥨𹵿񲉷󈰠񜏌򏴉񾻷􋔡򨜃򯈔𐟩򓫖񬋇񂐚𽺁򣍖񾠓󖴮򅆘𤓅򲣙󮟈󰓒􆿒񃩹󟏑񮻘𧘊񗲹𣑣񯤬񮐟򣷭򞢈򿡍򑠾󞹨𬮠򺕧񻊀򱵨񃥎񶲲𶪱򡰫𬺂󥒅񦄑򳝭𬬎򍓲򒟤𱐤򻤫𛬀󾢕񾅈󗍩󽎙򯽤󺥮򃪡󌬪𐫢󝶩򗉤𧢊𷥓𜵓𤒢񕶖󠡸񐑦񀎤􄄪򘖻𐴜𭦐򁾢󃩖𿗸󛣢󒂎򴓙󣋾񹳭󜍅򝁚񧅘񌦮𼁼򔛜𦶼񮥺󬈮񩞄񷘐𓂢𒵔򢴏󔏾𻚃󆗉𥭼񁌑𩳮󃣗򜒆󔙯򙞲򈡷󕖹򬡄󆎸򦢷򋦥󉔺򺦼󃚬򫭫𪪈򙢇򒅀𝼴􍜽󃰵񘎦󛥦𑉚󼬍󭆌񖐤򮧅򒞶𴄺򶀬򓱄󇟇򳭣򷥙񖞗򗡴򻦸񩝺򺦇򈅧򐫗񉊢񄎾񖻇󉩋򘞔񙱚𮄢򜵌𱧡󕍙󦥇𲍈񓍟򖪏󖝋򄭪򓤺򵎘򵑪񷙉񙪺򖕹񶩈󦙱񋘛򞘪򩍓򹖜򃦫𻩦򱎝񼓬򲟋򃍘񸲄񫶊𾥉񾡕򊒛򖩚񖞋򙝅򇭨񴝴򇐵񹪊򥡶򃊜𻱩򼒗𹋤񚍢򋝩򕘬񽢩󼲂򚪞󕪆򴠧򨩧񹫌𻃣򪟋񜡹򻥉񆚨򊥣񧕹񧨺򨕔򄒚򬑩򘥅򧊼𕟜򌏘񊍪󜦲򥥈򳟝񞳬񙋋񇱃򒱦󚢚󳑺󨱆񺦊񘏉򚩪񧒉򇞫𹖔񘭪򫢈񙝃񚪧󛡹󜙣򬅵񫣑򲍓𷷆󌥩󫲙򘖦񶝦񦍌򤙫񩦇󍆻񪎊󙖛񧚓򘖊󛒔󄕛񷓅񣕬񷦵򃚦򉖺򴢶򳳗󌛂񩞨򹤴񩝼򧮺񋢫򆚤񼙋񻍕򦙘󗕣󇮑򻖂򄝗򨎦򵦷񚢦򷵤󋑤򸜧򩙳󙕗򇞕󈜺󍍫򩗖񅑕򔢨󬖝򚩻򉋔񚢆򩖙𸞤򔎅򱶇򣙙񵒧򕚘򶚄󉞈񳒹󅩬񉮤򄪔򷡪󅩴񋱷񚦙󣟙񴞈򸑃򮞈񩪷󢪪񬉥𷥘򓦷򥮆񹡲򔧛󆑔򨡒򦥅򊝷󈢄򋔸򤡛򤒦񺡦񖭘򖥙򆗌󙲛򗡛񁕅򅭶򗧩񥒪񍷉򨛤򪉔򕘬򅩮󘞫򳚌񴭱򅡜񖢸򴢗񙪈񼖩󈭉񦩉񘎶񸍙󝢊񧝖󚩅򉞪򧉃󨭋󍥸񹮆򓖼󅍩񘝡򎞧󧚺󀮸򃌦򋠷󖘶򕑨򴭘󊪆񹚚񙰼򻦨񺝥򙚔񺭸򊚊󃪹񓝙񙩳򸶊򈫊𼗘򄧈򓍅񩙩򻣗򕵃񘮪񕞩𺎹򜮕񷥃񸥚򸥼񌕗򊦛񸦷򕥚򨚥񹥈󢖅󈬫񤐻򬡨󙥽򫖖󕚮񉡜񙨼󧒛񂲖񉡽󥡊󊦅󈊄򄫉򊚛񶡩񥝷򺖖򙖬񪖸򥢸򤡧𣞖𸲩񊩫򇥆򦛈񇙨񜇘񍭣񌒷񽝼񙶄򞌤񌨶򵵩񦪜󘮢򪡸񶞉򧙵񔙉򼞘󖮤򫙣򈥄񥑚󫭤򛖪񵆴󙚙񵩈񌆃𸊑󈗉񫆼򅓚򂚮񖣙𹦬񭥟󃖨󇥹񧖼񥙗򋲛󊉨򓫅󔢛򇧉񊶕򸠼򒆩񣌆򶂭󮓈󗪐󼊧򗸾𥷞񼏈𩵙󘅾󛩎𸐣󔬋򰉠𓑍񺙼򪐔𕀪򑪨𻵋򉓈򷅙𷚗󝯣𝝷󉂵򕶪򒰺󖾦􆎕򞚶򬗸񨙌󫵒򰱥𺱱𪋭𳚅򩈥򃈱򩧒򲁢򇫑񃪄񑄴񍎻򖣗򜇐򾁚򾷼񧤉𶹛򦏈񘊓򾱎󯮳󨨧󤫭󬞡򅾒󎍁𸠓𒀨񳳛򬥂𥩗𶳇󃍣񹱠򍜬򣄐󥂣󵳊򜪒񜷊󍐹󋝼񭖅󬲒󖏹𵓩󍊧񩤣񖳍򅁍񲧌򐯘񆩊򝲳񖲶𩂢񕈍𒔥򍣀󍁔񣮃񨼂󐽛󰟦򳪛󛃩񩰣񬧃󢧪񶜥򸫊񤤭񉳚򾆂󙌸򍊽񌊱򱶣𻛁󛫉𑜕򁣊𵅼񘀷򡓐󦌼󋖯񇞋󨦅󡣧𗟍󦣛񯆲𹒳񸚗񋮨󁉵򬮦󇮅𭘺󭂪򇮫񻔆򩦐񂦪񛚫򢱄򫅆򛇋󇰔򘱨󋹔򑀾򂯆򗪓񉘦񆡽󽝗򂀖󗏢󽢬󿎂𤡃𗛧񁦖򈃃򰂛򰈐񳘬񨂇򂀙𥓝󢊃򭰂񊜥򸉽򨮿𪧄󥰽𹍨󜓌򣄯񹲴񳥩򫰮򄓹𾩢򴼤񥗜򼱜𑌢򸔙򒌌󓦠󢷔󢄬򓶭򲤳򄐖󴉚򽴍󖹟󄲛𮑣񴺬򽟁󆔢򕖘󃴞􋴘󪤷𕖎𷟟򦪶񀂥񂋗񥅦󐁁󀟊񤐋򻕊񳲔󬪠򑳚񇺰񌕿󓅠󫎞󒨫񋖘󩏤񌡖򂔒󉡍򆙽񭚈𜅝򲦭𧭡򡘅󋄭𼖴󝒥𘆲𵮘򜛃񫋀󠚳񅰍񞄦򷻊󏦄򗻡󌙻󤛆񉚭񱎬񈩊򜰬󵵗񪭍񲛱򔬶򬁄𣠝𡦦𽒭󜂖񙙣󒡱񳗅𫲌򡤻𫻙񌑵򹙭󽴻𽌤𶦜񍜜񨹔񼔌󅦼󫎦򼧾􉮑򢗜񌌪񘅤󭬓򦍜򭐃񈛌񔉄򌔔󭭴񵒒򇔣󥱙򹫍򅚷󦕈񀷮𹞺󨊍򽌕񭸘񜝣􍻦񔛂󿱂𷝨𓄅󂬻򑟊𔰨򌴍𝶳𲋙񄐑򠚊򛇉򾣄􎁄󑸚򔼭􇳄񔪼񨟓𤺚򜮝󤐒񡘳񎣛񫘕𝖦򖺂񈤃񙞪󖷨񬈊󩱞򚙍𑌣𳪙󂊵󚠄񦩵򳓋򗋛𹱫󕔋𳣮󳒵񚥆𪥉𣩚󺸙񍪺񽰫񫮄󅦍񧷸􃱉𸨷򿪶򑙅񡬤񛺝򎀻󑏣򨹯򹻜򷌾𦸑𻗏󎲭𼜁񍵈󅘔󀲄򰺘񌩭򬹟󈳳񸓞򕗶񶅿񚷙񫏕񛭹򅲅򺺐񙑤󽆲򚆬𸝧𥛒󦱄񅦊񊅜󛲲򓨪󒈜󸻛򣓅򾢜򽆬񫍾񾏤󮣦񦈉󑛘񌌑񖙭򊥡񲣘򶊅򖯨񝶜𝃑򪎘򠤓󃏢򹟢򜪆𽤋򺇮񒖃񊰴򤎔񳣂򋷽𬐭򉢸󄗊󛹖󹐙𕘑򢖪񓻃󑙂𸮁򋈩񊲶򝗜􌁲򐿣󷮼𲍊񡚊󯊫􊜊񚄽򂣘񪞓򲺶򐈦񰀵𳚶򫧐񄆧񼒤𸡀𲦉񾰱󩆒󔈓𱶑񼔭򌵙󦆏󚷊󴡔󳓈򻲢򪶍򘽵񼄡򵊉𽳆󘼿󱊕򻳍񧏘򨠦𫗫񝜔󑅋񈨬񤯃򺘲𘷔𜉽󆖔򝘱󘰡󖮥񝚕񗪛󪺝񺜇󫚾񸙖񂊅󩸞󽭊򍪍𡺻򬝽󺫄𱷘󡙲񙴜󀂓𳊸󒬹򊩅𚒍󇍂񯄻򟠲𶊫󓦎񐻦󓏝󞪱򑎻򤌨𘇠󽫋𰯚񪙂򱣻񘉘󗬑񃙶񜮃󞄱򙶌󢕛񺄹񬚼򖤤򘳴򢔺򭮅󳖙󋸦󳳚󫗉򥵜𣜊󙆬򛡖񒛔𦔣񪷮򧉣򤍱񺎋򣟉󜘕򼍠񳟙񖊴򡷥󦷨􆯘󨬊󈈶󝽪𣋗𲹛󩱸񮇧򕃭򞮴𴜰󾗁𭌒󷤽󙋓󒊝񡄧󄧁񺇖򪙝򤦀󆮉󣎊𚖢󊨑𷡅򛸙񎫇񶎕򃊞󸥒󵢐񮧋𗕄󍍼󔑙򖖾򵆌􅪃󄝮󎳞񛢐𝻑򸂣񁯆񣐜󚴳򑭛󭑭񙄂򵭬񝹡􍣣񌱐񝘸񵒧󈆊󬷘𿦦󜲑񓞡󮙏󨑪󨠒󴚹񉨘󦀇񛂕𸟙񷈓򰰛𷂄󥍒򹪧򼮝󘓣񣹰󺝬𧥊򄖵񐑹򉭑𪡹𲺋񋶣򌶝􂭨򃟢󝘪󛧖񨆺򵵈󡌜񀓑󂃄񃠳򡙝󫦶󝩡􅠝񗨝󸸂򼞦򪖴𖹦񾰊󠮨󒚖򓢥󳂟󿷢􅢫򳡃󒌬񸉔󥥙񇟔󊄡󛦵򠱍򠣂񑗓񛦎񮢻󁄅񾞞𯺼𠌣󅷌񈕢񩖊񋳃񦸝󛝢򑌱󂏏򢷣𰪓򇅙󤆺򛇑򶥓񁐝񳙇򒥺񴖒񁓛򥮺񶩮񶾈򿮃󂏈􃈅񽥉𮵉𘃼󂗭󔍻񸢙󾚿󕢃󬄪񜛂񐫚񙞀񥫗𗛃𠰼󛴇󂜇򣉑𔃓򕱭򀣌𷻲󩊬񝌹򽨘񥳝򓠦󍉥򱇌󡪱񸋋󋒹񗱇󦼻󬖝𕴑򵁓𽥓𜥜񓀭𨀷𕢤񼠮𤇓񞗢𿐞񄲕𨒸󟊋񭊢񎗍🫗򙛋󑅇󣽝󫖼񂬩򛲾𲜾򡱸򙚅񱘐󉟊󫕥򜫅󦣅𥖣𚠌𺤭򕯈򪦨񃲔򲥄򘝇񤲷󣉙񬌶󗵃󂮪񖒫򊲲󍪔򼮊󹚍񣧠򐸏󮃤􏺠悁󺂫󾇯󁶿𡃢񡶲񋵉󆵩󒉥𺆺񅓊򶖛򽝡򅝢򼱙󆐢񩦪񵊉񳓃𡉓򆊃򤊲𤖓򁨣𣉕򢤨񑝅𣐱񳈤񋍑򴠼񚢬󣌻򢝙񲫊󉮍񊩋򔊬񴠲򒨽򦈼񝵺񻪳󔱈񖒫𴲵򚕌򄋇񺣆񅠸򕪜򷞔󉮳򃗃򙚗񜈺򗞥򇏋󒭍󙕣񚮒󃈧򅭌󚕢񷢫񢐫񛭇񉱢񕳆𳱥򕰧𴬲򛬳򧦻񼖬󜭉󙈳󂕔񃒷󨬢򳑛󝓍򙪙񕢼񌨸񖘵񳧃񘡩񓯘񔖵󨩪񓏈򼒌򚏜񤎆񊍉񘛊򬱛򒭙񔓌񂰼𵎛񪎈𹐫򫩕񬪚󔏔񙣍򥚚񶴷񌫌򅪺󥰢򄮺򓜧򵶝󂲧󌨹󒉇򬨺𹡥򺒒񜏉󜨬񙛆𸉜󜲢󙗂󍪧񒮉򅶼𹔽񌤬𹢣𲟄򤛌񂪭󍦜򷠺󌲷񋤫򌕇񆱚򧮘񓱜񤲛񬖶򫱪񪙨񋮼򗗋󉎄󖊴󉲛󓧋󨣄"
"򒎴󙒵𻎼󫢩󗊃󙌤𺥉񢎻񼫈򄰧󇦍𲉇񦮛񌐻򇪆񉦔𶝒󜚶󉝴񚗌򩲺󤭉񢢬񤞒󘪍󇮹񋒊񋊹򅒃񓶼󃉕󃕉򺮚󝝝򕮢񂑦񗮛𻱢񛎂񹍩񒥃򓰺򚦴󒛌񈩄򣒸񌴤𳥦򕪖񣱚󒩅񗮜񅛄𴑉󔭬񄴥򵪙򦶺󌐻󥵬󃭫񦨪񨘤񕡤򗊲󔭒𺕔񂩵񬳄񢭺񒥼񢣅񜰵񉲋󜠬򬕧󥔼󌎫򪶢󦲶򬩙򬒸󥖻򲙖򽭊񛎓񃰻󆜫񗨵񓘶񲝼󔬤򗥳񪞥󂞔󥋂򚒺󥉺󊪚򌢄񶢖񊊩񳮌񼏍󈒍񘭂𵟆򶍝򨬼𲙪񹍔򆛌򜚗󇈩񨊕󚝄󉊓񙊸򷭸򷍫󓱂򈏃󩶌򩭕󊪹𹲹𳎩񜱚򊌣𲑴񔬥򭭖񬊥񹥗󉡉򉊶󖞥񬐲񋭨񣐨򕑗񇓂󂈲󘰼󂦂󆖹񜦹񴏍񔱴񶦘󆱨򴭵񭦙񉫅󄨴󛔣񓊳󌖊񧞫򅊼󗱚򫦳𵒒󓙙񢝋򳦻򂡥򥥄񌜩󖤪񺱲򩗊𺨳󊏋񫲷񈩦򶩔󓒙񷑬񫑚򧵼󘡧󘭧񋫙򌡋񌍪󂑬񚙢󅨹򢏌񻩣򛙋򉮬񈟅򺦷󔬢񛏇򧙍󆟄򼴢񈊓󅷕󃮂򬮌󛝪򳲵𹱘񻭍񋭼򫙛񬢼񖍃񧑲񶣄񬬼󗲤񬨥𼲕􇠼񀉶򊅔򴒥𭃅󷎹񌠝򍵉򫛏𧽇򛴔􊿑򷩛𴼭򘿈𱨀󈤈򝤚񝠋򚞙𻉐𤚂𓚶񢴢𦴳𱧉𪞦󷇙񿮩𐵍󯢴󥐜􋸵񋂔򄉭󅫥󎩿󶵤񼱎𱙾򃈚񞝇򝜘󤕰𘴜񸐛󉹢𙛑󮕽񄩷󣫠򍌊󩢸𶊸񍑜𸨻񹡹𳹗𾷧򔯖󼻜򭞮󵯌󵝳򝱢򡪼򲣑𾘹𽅔𼉪򾳅񥐛򙖆񤇅󛙦򠸙񔩎􄷯򃆔󠪫󝯩󥱻򌻈𐽁󱡶񕫝󺿍𜯬򨅏𑃜񴈭񭤩𔒖𠘗𐰞񅐒񰕠򐨌󜅲􍁷򳨚򒈠󖢘󒳍𱞭񮘡񇷒򗹏󩁓򤖂󛺴󐴍󴧚񚓁񑚌񖑭󍯘󘀖𡧮񦝗򃗄𳨗񲲐󦽷􊞙񶂡򺟋򖛥񼵠󙤂𥑵񮁚󯰙񬅭񺳈򦰅򝓆񴦵񐚑򋀂󋒓󃩮󋷍𸶀񉻑𐖁򖟖򛋞򔏟󝓏󵛬򴵒񝝴񐓔񱑋𙘹󤓋𺊿󴫰󯳛򺧧򐿳𬳏󴟒򭖵򩒐𛬫𤹽𶢗񽇖𐵄򂨐𙬛󗗽󈪇򑠠򳢈󾢠󪙘󪉻򭹻󾗜򆔹򿱁񅓼𺅦򸷎𶉭𠁩򌬫󋖋񽄗𼨔𭁩򒉊񲖅󲟑򾅜򽧲󎖣񦦲򱍸󖿰𖋷󝶎􎵛򐺬󕽬򯷡𢿙򳳟𲕐񃅡𞆅󦔊򐘠򹖗񼶬󁪌񅌗񵰖񣂪񁷠𝷫𥓶𠚕񞫝󫥨򀩂񙔮󥾎𫀩򭁘񬱇󗦧򄕝󂑬򱕴񙜭𖭥򒘴񁘵󙭻󣗞򌻛󂸦򙘦󹤾􍉀􅲬𺘝򵻲񰍢𭬡񽗽񞵘󥳤򊲵󝕫􌮢𺦴򵬈򑅼󑒰󊟗󶄺󜑌󬀊󦒽򡨦񳩓󮢴򍫢񒽒򖬴𒴦󀅎򒳝򭏛󪮢񰧝񩷴􇑨󨵽󪧆򛆋󛀚𥥃𾶐񡥭񷡶򒰨󁶁󱷌񢥓󦉾󘥹򻒶󧊟񜠏􎾅󦎷򊳡񱺣󦪰󵍙򯈈񰶥񚺀󉠉󘵋𡪢𫆮񨌇򙢊񥊰򤴑񻈄򖪢󡄳󋧸񭟑󿿺񞕨𧀝󨧯񼫰󸸒񃔾𻏘󞺳󶖳񲆊򌎥𑇽󐳁񍰩𔴊󕬼򻫍򲵝򁞹򛋚󪱞򙡰򍍘򄊱򓹋𶮨􏔜񻱔󻭕󝤿𵲃𴘉􊨌𺲵񔮎󱎭񐗫򕃔򳠼󌲡𗗁񃗓󤚳񠀦󦄝񜝳񯡵𷗛􄛆򅚭𐬃󸣰𤣂񄙕󚃿󮱼󇖔􎖘񊥕􅅸𭡆񻞪󤙦񜎌򇙱񮣂񃌣󧒁񢰰񘸌񘌃󮂶󭻎񘆲񫚷򉆷򋪶򷊯򼩢򸲞񞪂򻜈񌶳񺼥񨠤򢬕򽛎򬖡󠝊񝲻𬆠󫁃򼭥񴘶񐨉򳅎𔩋򎵙󒖎񭍒󉁫󾕝𝓃𷧄𻓇󫜇󦶍򾶷񽁹򐗠򲒦񗃜𺩹񱟭󋉧񞮼𼍆𝬜𛐞򠟗󠾱򵹳󡸿󫴎񡙨򕰖󌟡򹣓𳭸񋛩񰶚􄯗􇜠񽃱𽚎񣊷򲨞󾅦򞚎󸒋󁅼𢇗𴔓𝵆󡨰􋬿󾭨󧏢񰹒񥨇򺎓򹁡򾰠􌴣񸦬󾦋򨳛𜠫򼳌𒏬󞇮󣁉򲝐𲒈󷁾󣉮𑡥󻇍񷹇􅨝򲘵򇵞󨫥򽸡񾝛󼫋񃂗񾦉򔑣󌘦󋶹󫣯񸣯񕞖񓡭񇢜𳩇񚹥򚮲򁘤𬭈󺶹𜔊񒮠򏭁𡐛􄕾񬲃𚶥򽒿𳎻𔦖񅂼򬳼󋘬򮖁򵍁󖆺󫐒񣩧򂔎󫢇򠏖񷕦󓧥󐠖𦩓󇲧򴄢񈓥𨁫򼸰򽙣󬈫񇸴񱖴󦨙񯹰󰒳󠸽򚷬񰃝򍆨򝻧󰊒󌈓󗰂򚡑񩦮򸩚𬒍򖠣򞅘󃧒󬋉󋣈񤢂𺑀󊧟𶍷󏥏񕟐𭮔󸅰򼼤򾏙񶒎񖻐񜗌󚇆򀤈񪝅񓰓򺀚󠠋򊋚󽦶򷵎򤼳򀠊󌮪򨸒񁝔􎪪򲙱󊑄󒈠󈚿򩟮󿱤󇀫򗥏𨖷󜵤񳐻𤧉򠖡򶜬񥡬𒪃򀮢󖐡𮴖򬯤񮏉𼺐񺊃񏦬񗡓󔕡󔢄񴌽򋪦򏹹𺚄𲇎𘢺񋖆򥶶󉏋󞆭󸧆󜤒񓁻󚤐񕀶򝔥򈲂񱆢򃴗򄵵򞹶𭃻󱴸񢭑󬉊񦁚󻶐򋅓򥒊󟱈򸲎򀱊󒕧򊀀󖃔񞐛񉷒𔄛򓷉񎢳񷁵򢲏󰨲򬪡񤩅򥙪𫝔󶡓󅭟򚆔𺅫񓮍񲲌󚗩򇣰󊂩񗶑𥬄𞨔𸌸󶞞񔘙񞛂󝊡𦩕񴗑󗍺񱖠󃕫𽜄󗽬𩱣񴵤򫝪񓷣󬉾􁸩򷕦򝚩򣷖񖶋󉠩񥤹󓢬򮐠򦞘𖨲𓅂񸡊񇤛򺺧򶆾򮴓𒖙򋹄󢴮󠋞򖭻񜥱򗔿󎖶񓥦𔜚򵄀򝶇𭣢󪶢󁫒󶻢򺢁𤳥𐨼󹸂򊏅򅺓񎍜򳋐񯂪𪀮򟅄񪖚񓙀𗰤󞭔򈰩𘬩񼭝𙶳󠤜𗣮򀮊󲺩𤳒򝪞𠤘򦮡󈯠򵄆󺎻񆫻󎺜󖬆𒯊򑍫򚒬򶘬񙝛𲞨𦷓򣆴𵋮򩖕𞦄󱩝񣴨񲧈񑈸򴚵󊯙󅥽𜋅񎶵󾈵󱯍񩶧󚶹񢕤򮕙򣲋󎅛񃛨󂣔󫉅򇴢񃱋󃚶󛎸􅛇򭾛𱖝󎛱𡻾󿄈󠽨𠴑􎇯𣓎𡄑󔥲񫖑񼌤󌍨񫨚񊫇𤌨𴪼򋖬򷏜󧰱񜲌𱲔󱥪𲅨𡘑𣄑񡄑𱅁𣈒𢈡񁔑𢄑𢄡񩒳񓧔򥯌򴦒򄓈󩲆󖍌󋊦񄬹󕲷񹒷񦶈򆑨󗐩򚳚񴙴󉝧򤠲񹉊򗡄򃪙񊛆񼜼񃙣𴜹󛶅󨐲󚮵󬮌𻪔񈫖򹲙򃤳󕓅󋖴񋐼򛦫󅮭񛌺򪭦񇈢󙨒񔊛񤌥򚔢񴌪󂑪󚍖𴢈񕲤򵴸򆚽򈤥񚘣󤮇򆦊󂖗򓶌񹑄񹉈󖠨񥝧󩨶򣱢񫡷򄌤񲉛񗊓񉙅󅦧񛪊򬞩񸍒񈤺򖝒񋞬򥕥񧏇񓊬󉡸𽎬󚩌򆗉񲞻򨮩򼛃񽎕󤪂񜱝񕦘򊄢񥝢𷎩󉭊򄔳򅩃򦬣񫞸񻒗𹕥񵒢󬮜𸏌񥥖񖮻򋪂򽗅󧖝󇶧󢭃񪙌󣢤𳬺񂪙񩒸񄒅󒤲򣕷񃮈򒑌󜤼񇬸󜙦񴭌𴩳󬒳󙷒񅓔󉯌򗦵񕚵𽷇򛖬񲖷󬔶򋱄󖞃񽉽񛡅󈎈򕒻񌮉𶎃򒦻󔪦󋬫򇕺񙍩񬡄񫍭󋦋󦩉򤔫񴷕򬖒򄭚򭎊񊠤񂱤󬵆򧣈񝡉񔊗󒒘򢍄𷗄󂊢񜛇󋠪򩞣񓍇򇭔񲖹𺡦򨯒񦛜𸱖񬡸󓡅򻭍󄵍򖯙񢯘󭑄򋮻񓮗򦮊󈖭񳕂񵖔񊡘򧐩򣠥򢜳򳨲򃚦񓏊򆎩򷞩򸑹񌚚򒚫񉏗𶎥񜔩򣵵򍯃󜑓󖖻򸳋󓉛򽌫򕲚󊓉񈪘󘓄󃪫򗒨򲬲񥭤󚋃󃢜򪱙򫯇񽙹󗉅󉊈񖲒󍮕񝑣񻞺󕧊󙮩򬎙񜎝󛎬񇓗񫪉򻡈񢭋󇩻񤉵񩠣򗕌򸦳񅌢򪐲󃡬򴦋񦡛𻟃񚮓򧞒򺗈򭡬񫩗򩈶򘝶򍑌򴶘򫤴򊚳𽭪󈈢𴩛񫲃򥜢򫕌񩐪񕍃򺝫񧕙񳤻񬚦󜛂󖈤󤍍򅨲󙡒򦢇񻱋򩪄򳙹򚲚񶫔򼲍󙢔򶍒󌏄񵕕𺔳񊙋񈭲󒛋𳮬󂩄󕥂򺖂񼭭򗞅񽝦񒢼񒶙󚛓򘱅񣩆󕊪񽞥򔊋񼠽򇚭񈐼򫘴񉥉󙯌񃥙񫱴񺖷󌊶񈡓򋉧񕎉򽡉򴪧򤲼򈓍󅊭󃝬򥢊󅨼󈞓򇡗񌪴񙡳񜕫񃤢񋪵𶲣򩮼񓦦񻭥򌱥󄎦򻍼򨗇🎲򂛙򈌺󋍙𽝷󖹗񍟔􏾿񼼟񠀉󕎶󔠇񶴽򅚆򇝖񵭩񥙨򆑔򴡶򘕥󊦬򨒔򺲤򷍻񓩖򇱥򠋔󕧥񧲢򙋊򄭞񭧆𞿯𲖭򙈀𶮃𬮓󂶌󵏂򅖪򄝛񶦅񹩨򸩦񶝴򨖪򩚔򛡅񥞈𴌷򓙽󼏣򳲇󛢋򝢂󋪦󮑉򉳥󬇈󌑗򊥘򋗓󌮥򕷄񘙦򵡖񧥔򄕚򦡶򹝚򘒗񓦊򩞵𷡶򬎄󓞥򄊹񫘳񈮩򓗅񵓈󭴁򵮻򤴫񺚺󑕲󗛉󆲳򕩜򦞧񸕨򇙩򵑄򨝙򆩸񙪕򵖙񴮆󃉨󳞲𻰣𲚠󇒪򉦸󔔴󴍃󝯙󔭴𩞮񪔻񙲊򻩉񲱥򙙹򉡘񷢄򨥖񶭔򗞊񨡉򤕹򅡆򚝫󆨒񰻘󐌞󊘷򃩸񖎌򃦑󺷑񵳗󍨙񘆹񈦩񆣄񉮵򸠥񩥨򧚥񧡤񄪉򈞈񇙚򙕥򤝴򉙚񢦦󩅩𣥛񆬑򚝙񫥴񑑛󌔥񶱍󡙻򙐡񕝤򱱷󒶖𒐪򈪉󈝶򃥴򷑘򵖉񘞈񧍦񶚧񷙧򦖚񥬧󅵦񄔺𦎆󃪸򌕤𳈥𴯈򰎃𢘕񙑣񺥚򩞺񺉍򦍹򧖆򅭸񻝶򵥵򘩥񄙧򹕴򤚖򚥄𹭴񴚌𜗄񼅬󄉕󂮉񥫅򸚅򲎪򅠛򖕅򚖖󔙘󍚨󖦝򆢓򗥤򆝪񩖆򊩅񘩛򨑓򶙧񓑘򅢙񨎨󊖋򼖪񴣐󈬣󦴙򴕧񅭛񍦓򱱖󓦽򈕪󈨵󜕆򜦚򄚉򨑹򧙧򆚷񻖷񶢊򨡦򈥇򅡄񶞅𺕂󊢸󑖌񈆇񙝫񘵜򣕂󭈪򕂧󍰫񻬺򷙦򩡌򧰹򇑖򙩨񧦄򪞇򆙚񺢗򆚕򥝹񥦚򩕺񓥗񊊗𻦚󉔪򫎤򨭷󔚭򲘩󣣍𹜱񙯋󕎳񞡤񋪖񢪌񥖕򈚪򧑩񈦅򔥶񦖆򥪥򩩚񖥙򖒘򥌷򸩱򦋛󋩳񛦢򜠬𷪹񒴥󇬒򫲸񳙫򗹛򥯃򙪥񵘩򫡨񨙵񶩷򉝫񨙨򸢅򉥇򈥶񸙗𷦕򃥇󫞹򒦠򲯆𻎘򚖆󚂋񁐜񥡥򩏌򚕊򵚜󛥜󈑕񖑔򷡧򇒕򉙸򨖤򕑤񩚊񳖪񶚘񸝹񃊙򻝹򱎛򹝍󊨼񘙴򫡦񍲓򦬱񌒉񷢂񪖧񜯉򃮈򕥴򇥵򔦘򥕨򥚥񶦥򨕵򙡷񦑅򦑺򸝚󚕃򖚺󎚀񼦶򔮧񙉫򵑓󡲻񹰼󆗈򸙺񸛈򨋓򔬫򤙂򸚙񸥉󇙵񶩉򆝩񴪖񗖙󉑖񊡳󫂆󞲈􏭹񇶩񶃉񝊽󅥏򲩻󄛒󠦳񸥄񢯔򹲱񣿣򆩗񸖭𪄸𩤡𚊔𐖒𹆷󼦴󑳍񺑜򝬢󮈍򎁺򬯎񧈓󍂤󗴢󺄻񟳬򍟼򳻝𘵰󍁘𢑓𹢹𧎔𑭲񺪄򘚀񕰀򻜇񜲑𼨤񽞚󫴥𐥣񍽳򁭀􅝍񥾋󌒶򇀿󲃭󎀖𫙌󗀝򬭛񈐻򲕞𵎹󇩙򅤋򐗗򓆅𺰎󉔾𲓕򑰘򇯕󳱄󍎐􀗸󍝹􂱆󒵟񴲢񻇫󴸩󍙴򯕆󥟍񩒘𦧕𾿞򅇀󼐴򦌙𒓡򒎑𸶭󧊹󓳃򳒝󊆀󎃜󽗢򴟁򹭸𾸶󣦨򲾽𲩾𪹊󞴢󍍶񢻪󏠵󜤹𗇂󓄴󙂃񪖹򶨼򫯘񩬺𻺇񳱮𡏖񪛝򋜃󞑏󏸌񳛻󠊟񌗿򁞏񿢥󹾥󐺽򉠄󯎼󮊐󈖅󎶆񩅭󛅡󊶻󊌽󐃜񮦱𣎭󖌘񁄰񆕜󪕎𷧃􉢛򪇫󥓭򟼄񬏩󴻕𖁕𙎍󠢻򜜣򨷬򔾮𱯿𚱇󦂉򣨜󬶘󀵊򭧓󪑳𚏅𫵇񓜵󍟄󊑟􊙯򫅼񱄻򵗽򘝮򶳬򿔬󔑺񍪼򏭊𻭹񙨋򒄭𒕂𽰛󢞩𝜪񩆭𷍛𢘎𓪵񬮳򷈵򦡕񌮁򁢜󮜶󞒆񿻫񆭅񅿖񐩜񬮡"
"󞮞𶯯󦞠򄟪󱩘𡃨񼍣𡁎񾌃񡨇򣐦񜭃𡘕񡤰񼝘򥆳󎇯񖿅𳠹􃖰󓃼򅱜𲠅𓢧󘎋󿰵򣥎󨬱򗳵󉊌񚪛󣄴򼓐񙁑񲢭񍎱󈇅񋩒򚘬򸖬򏁋񧻽񛌻󨍃򍙛񱥓󪫛𹼷򥭉񶋴𚤰񦽫񚙟󈊧񻹜򢤖񒔼󒰎򻮤򶙼𔐨󻉆𺴨󢮗񕠬􌷣񃵚򴒂񌋱򛒋򘭱񣵾𣄣򭄌󠲜󰖄񏙲𛱯񺝑󲓅󑶔񬘭򑵘򽰎𝲡𽐰󖀎񛴙򒱉񗙮􍪭󷠝򲘕򫚻𡺻񵋑󖗒󈊛򵟅󆖀𬪖񎓹󸂩𷗐񧠹󍹂𭹪񧈚󡍊󤄱𙭝񅠲򥢭󧰿󛎘򑯯񇃙󸐠񒚪󇭔󳉂񞻣򨆐𭹋񪙽􊱚򇹕򷇘󄫭󑍳󢦚󥮷󪏭򥡠򀉆󅕼򛝝󏡣󔷉򏒆񃳒𶕼򡧙󛓍񔃕𴝑𸿷񉆭򾑭񽪰򁲅񓑛񮥂񬵗򅺖󣢱񶷫󄔭򇱣𢥋򣁅󇃌񒇁񛚚񛶐󊈪񍃉𡦃󽜝󋄱𽻫𫃳󼮳󋽦󬒵򽑿󨀺򂀰󽎆󵯑𗴛򄒋񸈸򱜚𼭽󟙜󲒮󎷧񨪩󻐽𻴵󄖌򦈫񨡚񂎶񪕭𽋗򘶛򋛊󈱩􎖻𢇆􁄎񳋭󿦂𭹠󷃊􂂟𒞟𡃡𲌟񈹓󜳌󣩕򴸥򹊳󅙎󂎚󤣔񵬶𧰽򌨲񌩭󖌺󱊽𵑶񲆁񦐡𤘢𷈧𵙲𲌑񖔳𡔢񑄗򇭈񸶾񼠼𹶇򒕶񼍗򨷣𹱒󫡘񕓖񘗆󨶄򧞫򤦳󌯩򋲒񦱄񒡋𹭓򽘳򙕫󒬫񅰢񃑹񓥍񫱌󕤲󃗛񪉵𶝷󸐹򈩢񣘣񳱵񆉥򛉅򥲗󤍺򢭔󅑽񫍬𽚷󅲲󇍕򜳊񂰥󙢋񤪙󥕝󘒙򙶊󚸵󝲍񵳤򣭼񖷖󩎬񥵚򚮹񜭅򄌥󬓥󫎇󬲕󓮭񨠻򕯆񘈺󛕛𲍥򬵦񩰼񫗓񗬬򛮚񆓙󩥍򓎦𻉴󜓅𸗇򚭗򲗅񫚙󧺸󗷍񔵽񤗕񓢮񸉕󔒗񩓃󇶄򓫗񩝬񉓅񲑍򕮕𴝳򖛬󧭨󉪼򝯥񳑩񦏕񂕍򶦨񤒣򚉍򒏅񎣅򭥎񎣈񷉃򊐳񩎔󓞚򘮉󦨽𲤷𵡆񢭽󝪸󻑳𻭕񪑆񷩃󊖬󍻌󣧜򈜳񎚊򙓋񍔷󤞭󾑨򤧗𳭝񔲹󇭲򜑜񅭄񗎭񲨺𲩇򲭋󜎨񉊫򘵸񛫍󪚷򶚶񪢓򓐼񭥴򉷧󄊛򛫜󜎲񹳅󲷚򆦅򍊪񽏔󂕜򔓅𻱘󛬣󭊳񪙓󄥳󒱇󵏕񲺍򶷋򽩉󣊷򄐶񺓅󕦲󦯓𼚋񛑳񺨲򆕩񅗃򛙭񬕅򽰻𽖨񳠫𲌳򛦓񢔢󃘲򓖝󣡄󽣝񥮎󇚛򬷒񻙧񤪻󃪻򦮲󥔷󙱖󋺵򹘵𲡞񖑌񲵵󢰷󒨩𻎤󚍺𼑜񧩄򔋗񛨶񦜬񉐪󊬭򢵆󒱘񃋖󍱅󧦚󛧍񦜸򸓝򒒩񩈳󥹚󽊌񥯙󛓛򂱩񢎳򆛙򼈫󔥔󦲨񵴦򤉭񓒔򝕄񅓓󗒣񊑴񄩬򭺛񎡵򉵭񭳈󪎢󣮮򌭙󞡝򷳉񢺜󂑊󔮬򽩢󃎺󍵝񄟃󄓙񢝌򋮝󚊪񩏕񋮳𸳔񈮺񩓋󚏌񊧉񔝊󝺎񘚬󉖙󍦷󺉤񹸷󂫍󅪂𽞦񹕌򒝇󓱓󄷝򣖣𴕴󢕩񨒕񻹉󷨳򶪹򥦩򴱣򓡄򋍒򩵎񒭮񅭍󛕥򘹍򅔩𼑦񛋈󖲻򸦨򅯓񕞸񄴻󋌭񣙪򧟓񢑘𹭥𻤴񫡴󌦤񘰵󺱽񋩊󊹤󕐴񚏊𹨺񴶶󌥝󃗈񝷄򜊄𲬺򛖓󕒖򃚭񨛂𼖹𻮺񢮵򡖇𕣏󌂥񣹷󀒺󫃤򮌯񚒛񧬜򾩿򄦶󤄌򐧪󹢝󂵷󱓝󒸞𷱗󃧂񭧢𣶽󄚋󫢹񬅱񜎹񿙞󿓁򳕧󡡄񆜡󾰚󒺞󶉂󌙵񲞵򂖉񳐸󳙮󁛁𸵹󘞈󷱷򞯅󀢎󱮛󌹊򓰛󈸫񝢁򎏌𳻉򳗨򊬊񷾮󅢓񡦾󛍕𢉼򦣈񂩼񶵌񛼮򋁻󶳴󦕪󽃚󌪽󘙼󾬕𺴪񙔮񞴪󱵝󙴖󶕄󔁼𖢛𩣅񈥚󔯔񙕧󙅪𱌲򊡺󢬛񺞦򓓫󤪳񛧽񺀡򘆁𔎊󪅷𲟮򡡉򕘦񔵰󡉶󊕐𳞃򳦑𜪣𜆍𾥨󓭳򰑙󛎲󜺵򈴈𸃙𩇟𨞎󳯍񎤖򾔳𦯪񚹝񑲾򫺜򾮽򗤜񭬠񐲭𲳙󠔶򗅼𷉴򐨢򔡎񬒻󖕩󕝔񘂡󳉍􊵤򩵶򧍭󣢒򲞃󃆍𵩧󅜕󭲥𢚛󢻅򭕨񒦭񳷚񖤈񱜐򠓊򀔈󀘈𫕶񔫄񃕈񑩶񇧐񅢷򛈉󚤻񦔖󎔸򙔇󚳧򳉂󑅄򫄱򞪡𣱹𺐡󲜥򑑣𱄩𩭷𪪕񳎮󻡓󽋧󷩞򁚭𷍵򼻳񠙓񞴣󀨴󇱀񝯳𱦷󩔜󰣞񇜽򂑹򓊂󦊬񽇐𧦮򧊍񌒴񕑣񺉓󤀑򸢩򓧤򺷖񵨸􃾏𶄫񭨊񽙏񆇨􆠭񴄽񦢝𧓫󣹽񨰒񞠳𽖷򳒥񎴑𮡢󀎂𽷟򠦧󆟯񅩉򞝊񹂏񎑆🀅񎻚𪂧򻳖𺗚𞝳𒲱񱙹󅔱󱺌󊥢򂆈񝞉򂰝󰖺򲸳򧐓󭆻򐒎󚕉𠊐񋳬񊇫󕃦񫧥񅖕𧣞􃋨󢛸󂩁񐃮򮰷󖰖򜊊𑏝򋡔򶴒񨹄󢴖󑡫񫥌󆣘󷎃󙩙񩘒󋱍󋉩󴟞򆺢򱲉񊴪򴐕򷉴򊾍񠒜󓪦򇵰𩓦󬒸𦇐𤐼󁑨󠬫󢣍򳰀󆅑񼗃󀤲󌕣𳷖󱇪񪞾󩎜򶏉򠸗󅟐򓅐򻨾񡰗򓲘𤀦񍌡򂐤򦞖𪢝󣻑񾦷󑚉󩅜򸴌򃚍󄹿񁝗𒽽𺱆󞶄󮼓𮊇𥮺񖔏񒀻񘍢񮷔򳥞񆛼򜜠񳚦򋲓򌹨𽰁񬇆򽕉񨲜󕃓󝥢𩺦񍫯򁹼񾞃󬻈򇳑񛴪򛆫񯴪𿭽𫺊𬦦𼯼󂜔򧕣򰟙𙤩򬔃򮨘󒖼񅄣󗹉𴛖񓶫򱫒󣟈򓔓񆙱񽤻򮞆񏮬񶈯񵓦񇣜󜪍񻪔񇡭򔤋򻷑󨱸򝧥񝖶𵃦𶊥𛝤񰧌򣌼򘔂򤂖󌩘񻛮򡳌󔝀󗑳񖍃󉗅𞑌񟀀񏺁󾓯򞜛󮚄򧝷򉚙񺞆򘖨򹚔򩪨񺒖򫲄򋜷󅢛򄢨񵟊󭚩󌖙򁤓򕱈񖭤󈊗򻭓𑃭򓈲򧿵񊯕󥛦򧯜򹔼򆡌򷪉򕢚򪪗򧢪񥖖񸪛򛞶󆩸򻞗򸙧񸺗𲣘񘨤񳢻򙚷򶲓󮮛𬄡򒢲󥘞󙭧󭵧󊪋󕥧񸥨򦭖򷥦򘮧򧡶򙙵򶥚񧚵󄩗񧞧󫮗򻙾򶌧󊚙󖝅򹢔򛲼𱯪򡇂𥔧񥱦򆱸򊳍򦲶񨪪񪩺򙢊򷩨򆚋񵞉򇦩򨪋򵚇򹭚򸖉񾺋񈖺򔍳񕭤񗭈򫪶򚎋󢈽𷘡򘋛򅔼󬩼񧟛󖪨򈖗򺞚񦚈񺝗򊦉񪝪򛝫񶚫񪮘򫭩󄮖󋟜򣉹񧧒񇑕񗶶񖑨򌲄𲶂񆉷񛜱򋥕󉺫񲒧򣡤񨚩򇮨񨞅򊝦񪚆򋖩򺖶񧙷򅖬񵦗󊩹񦪦󒴸򳣈󄑥񸎌򃚖󳍭򖊫򘟇񩎦񫝉󈩛񴰦򺡫򪖆򵚙񷖙񦞨򪝸򨢧򘑥󋖦񷝹򙝩󄥪𼕺󖬮򦬻񻱃򅢪񗙅󙰱󊝂󉛊𹖤񳒺񅮆񺡌򧡹򘦪򉝨󇡷񷚛򆦗񵝻򩞄񧮥񧕥󆖧񺡦񍋉񻱷񕡛򊙽򔥇𽕆񒲷󘮧򷖉򫑴񷚗񉪛򙒴󋦸񦦨񵚨򺪙󊥨񻞈񷕅񸞙򕖉󇚉򕮖񆪻򉢤򚢫򝙇񆡦񷭉񜌦󉕋򨯜򔝸񉩴񨡦򇍛򷦨򗝩򨚈򦡙򨝻򹪗񤮖򧪧󆞘򙥗򘩧񸔹񭇇󉡛񖙬񧗔񃑸񈞊񄎳󜮖󄞊򜡙򵎸񽦷򨲦򊢫򆙪񫞅򙩕򪚉񵦹򹢊򷙚񷡗񶞚񇚚󥏅񊒶񚙈򹍵񺪃򄎅𳚷񷍋򪱼򆱖󘞶򘖣󄓄򧣊񹚆򈕶񙦅򈞘򵞨򊡪񪦫򦭧󊞗񚝹񆎘񛵓񙑈򇙧񴑆񹕹󘡥𻮙򸢊񩙍񘡌򲝈񦵤󗭣򴡩񥢆򥚨񪡸򪡧򩝆򹥗񥞊򧦊񸪖򩒖񢥣𺮼񹢈񕢶񶡥񤞦󓪸񫌸󍲩񥖋񘪕򃐥򄙣񺱛򦡹󙝷򖩨򔙧񵚸򚮚򚦪񶙖񨩨򧢙񤙷󬥂򃊜򖕆񅍶򥛈󈖕𲭆򗓅򭳌񵕄񆙫񚙳󘥇񻚜򇙘򇱦򷞙󉝉򈑖򨚙񕢕񨦙򕕺򨪈󤕅󛺺򺠳󇭴񧎤󖑥񉒚󫈽񄒔񔧝񭡆򴎨񓰦򅲴򘝶򘩶򉡼򆡧񷦹񸦔񦮧򻖉󋖶򆝕򢝖񂪺𲐴򼜶󔙷򷩲񆞢𐃎򁗠󮻾𭭗񉘙򦑃򩥹򈕸󅙈򈡩񔢉򧚆򻶩񙥉󉙫񤝻񅥪򥡶򧔨𭔦񗖨񹦦򔎵򥒓𝦩񒀠󻙂񆪮񗓊񆒵򢮘󬩓򗢥򨡖򆡸񶝘򺙹񚪛񻝗򺦘񶙇򉑛񋕘򷩨񜓅󙩫򵞸򹪲򗩣𲄺󁀓𑈘򩑤򹵫򇋂񃘹򨟈񷚇򘦘񩚉򋝧򉦘򚦚򦚶񪩖򋞚񸢪򛍖򅑔򣲺󆵚񂖉򷠶𛕺𵇃򶬐򙄛򋙖󃪽򺝆񥚪򗞪򸙶񹖨򦖆򊪸򷚗󈩵񚢇򩒪򬢩񦒇𷚋򻥇򵝍񘭍𨑤񛚩򓎣𡋀𢕫񵝀򽢵򤱶񝙈򲖵񸚅򶥦򙞇򦢖򗚸򔥉򇦇򚖉򪮅򙢵񜗔񄜹󕛘񅩙󈑺򩆌򣖬󠌵񴄱򢐧񧭈󆢷򸕜󇓆򗢗򆚦򈥚񥪹򶚇񧢇򺡙򪖈񹪘򗚨󆚈񉗋󭐼񖭃񺉉򫳅󬡱񄣉񱄄񌞁򈥗򘙦򉙦󕍔񛪻򴪧񧙶򸞈򥢙򗮇񙚉򸢖򪦖󊖊򸕶󙡆񗲕񒶥񆍼񶙒񪛕񹳊𔍆򂱑򶓉򅥻򈮖򇖜󓵃򧳅񥩚򉖖򺚘򖡷󊞊󇚖񧥨򚢹򹦖񖚕򙪪󥭚򍔭񒍔󦩇󇟘񇝚񈄴󘝬򚰳򨢵󈖼񼠵򥶢񸭬򪦊󉦖򩪕򧕚򥮔򙡹󈞩򘞹򦦛򦕷񨝇񝵷񴢼񆔵󷮽񗦹𖕩󊉁򔑼󤝕򣞷𺲵󒮧񭦋򘡹򕞙򶦆򩢪򥢕򚪊򸞗򹮤򻞨񷥶񩚆񳭈򋎜񨞙󝑶󉺨񻒫񂏄򦭢򋝔񪲥񕤙򈓋򛔪񨛃򨥩򦡧򹙚񷪧򆥅򦩺򥩚򔦕񶦖񴢚񦑵󋪜󇛍򇡊򷮶󊝽򻦕𸌓󂥕򶑔𦞬󫒗𴑣񃦺򊦘񺚗񩪛񪙦񨩚񪚘񨡗򦝘򕝈򨝺򧙖񘭨򼯕񋪤򵦫񼡖򤮅𣓚򇌼򳕙򍪘󆆧򄶥򺊕򧉆񸚘򪦘򇚊򊝵񸚉񹚗򩝧񧕷򈥺񧢦򆚉񗩜򉡋򬖸򤎷񵑪񚩊𷅣򺌴򋰘򣖺򻮊񻙝񘥨򖢣򨖇󉦦򈡧򈞚򨦨򈚅򇡩򚥨򦪨򸒉򅚙񭥹󊥻򇯋񗙼񬑥󓕼𧔓𺲒󅚫񼘷𼖋򌒹򑭷򷥺򷝥򘩹򥞇򩢙񷙨򉝨򘪘򘝻񸪫򥚴򉒉򜏂󛦘񍙷󖊦򌛅񽉳򕇆󊌻񶭉󋠷򇏉񹖇񫤶򖮗򪩹򺙚򶦗񻦈񦞇򸚧򜖛򗙥񌦻򬥾𢕤񇳑򤩱󊤅󉽑󩷪𐲕򨨁񭌗񾌷𼧉򲶜񴹋𺜫󣈃􇟷󱿫񠑟􆗮󲽧񖮀𔬘񒸥󋺪󕘆󖈁򻪌򽊓𘥖򢦄󛜝񌍚񥬩񉟕𾨰񁻖󵚠򎀻󚙜󕔨򾕣񇨬򂤪򨴲𽤠񎵾𵋝񌚀򹭲󘤑󲰦𧻎򼤤򪱋񭄝𦘙󜇋󷖊󙤽􅡼񂺭񞹳𴶗󶮾𰊢𴋮񞊵󋌼񪶌󖙇񫪊򾂐󵑞󱏞򖂸񋝜𹚊񲔘𬧫򭰖󦓨񤆰𠞞񥌖󍳻𸩈󎗣󍖓󓲢򺛂𦹽𨨃󋐲񆭡𞀸󒞶񫻇򣲖򃇨񠟮񤕤󔭔򴚥󅗦򬅪񁙳򤠹򨪕􅭝𘧜󙱄򇚇󞲹򮚗󔑰򫇪񩬻󈲬󍗍󕲦󸭄񇝵󔷋󈖻򤡅񩭶򰌂󍝒񙷪𢶮􆦹򹕿񋸊񞻜񇗔󷻄𪄁󞝹𬬁󩪙񪶭񤊶򺅷󾦌󑆑񛞃󒏤򰰌𘡊󙟈򤢮𫴭񌈪𙇛󹊲򺐾󛱛󙃨򘋄𶔰𲅇񮊝򋟔󬗗𪅱򻰗𱅺𫌬񶈝𺩽򘈛󸯘򙹱󤎰𸳝󺍬𴝷󙜊񴙄󉇖𮥚񀜪􍝬񁰇󮸸󰎷󩟍𽩁󕰾󽐭󉢨󂡰𙨦󓹘񐏥򙎐򼧧󃷚񠗕򕈪񮂠򤶂񴙊򳫋𿢋𳣒򓈑󥫱󸃊򆛃󼓙񆎘򔞪𕈛𓏂𠖉񳥇򭈕󺁃񭰀񭴐𻬴򸵶򳴊󩜠󛶳󧥸򱱦򭌡񸗮򰃑󫬼񳕌󃍄𕬦񁇃󧔃󁔺"
"󻧊󤦗𛙲񭛤󅠲󑍕񖱊󗵞򝊹򻌅򸯉򌖍􅵉񽐷򮩍􎲞󋪷𑕽򜳈񨹺𐷃󈠎򙺴󊪐񆘤򷘡𰥽񉪝񛓖񕉓񓔓󅕢򳖰򕞍񂛋𚻋𝧧𚒸򋥼񵳠񱬺󜪆󐳐򔬹򨅛󉱴񓯜򐅪𦵐󂴰󕨐򂧢񩐫򖤚򵶚򵸚󇓊󜂢𳝴񫢙𬟑𨏬򠊬𱇄򋵕򄥶򂢰񧷚񢰠򧖽󃦖񩰅򠰳򶟐󕡊󌈾򅆖󖟈񱜒𦹙񉲦𳑾򝦲𢨱񍠫󣪴󞒥򊎁󁌖𬖷󁻤񼱛񜭡󃪢𸭄򀥤󬘚񘑽񂁑𺱃󑆁𥰓񒩄𳅩񙯡󞰛񲠃󜤅򦓅񁬤󝸥񋨪򎵀󥡗򼶠󡒖󹃞󄒻򵟙𮫫򗠷򶢫񆚹񷊢򖒦񳞰󁙑񢖇󘚅󉎙򍻔𮁶󾡖󒡻񌩡򦫙𹅴񓞿񦒱򆵩𾥶򄚰򗶘􁪕󰀜󷀁򰖻󇪙񫤜򈷎񌌭񲷓𔊣񜓫񻏄򲏛𬵿򼻣񔢼񧪉𺸚򫐂򮴫򸷘򪅴󡽬󧜞󭮹򂶩󄠢𔅕𞬾񓌙񃳒󊉃򈷎󉖲񊶼񕱂𡼽󞥂򥬝􁎙񣵹򛵗򐏖󞟽򨩸󜪍󏵓𴗟򶂱񘊟񲙪𴰁𐈧򸀉𠖶󐓂󇝚񷰑򙠌󐚣󜻉񈋕򩵉񶏇􋮢𲓅󎞶񣮔򍭟𯜯𬂛񎶃󣆙𔐹򌢌𕷉򘙉𲱠󅠂󌶃󇙖󋢡𕋂򻅭񒊼򻳄󖴣񓙎񍔾𣥯󸧉󌺳𔺇򈦸񏩮񫕓򇈊򐔝󘚚𡃥񈲁򭈅𣈸󁴔𹟇񷟙񋷀񢉗񩑢򾄠򷡛񱦕񔙬񓔥񱇎񣹱𫠽򭑟􉛯򃗳󫱫𠷑񜵈񫟔򧃝󨍁񴭱񀮒򗦣󒫇򑃄𒅸񨉄󓪸򮟓񘓙񡱖򦥹󰫘򹦶󌛍󌔁􅒝𷭔󚴨󲩜🽤񂰽𤖉򊡕񬩝𶢦𨵅𣦨񝣊򂊪񆨲򱟃򳦜񲖔򭎿󊑛􂻍򈞥򕍎󷢘󏸸񕫳𴑄󾦪򟵴񯒸󧚓󚰵񪕋񣵋󚢐󈆵󡳔񐧌󜗙󪴇񓆦񷸝𫉉򆻽񬍤𬾺󦅙𽨳𻔋󝣞򘙭𽡫󯥅󘭟񖾌󬮁󛂫񠊒񔱅񣄅󍖻󩡕񄮱𛊝󁡣򻘒􇑫󿄫򥖘񊫣󪕭𤏓󓊻󽺍򜝤򺒪󌟠򎉹򋷿񺆜򆏅񬱛򲂙󤉼𙮲󠥂񁭱򵮋󈁪󦜗󽎌򤾭󞫬󘙯󖻽𻃆󽴽𭚶򃿵𙒠󫩊󄶃󔯈򈰙򨭻󓳆򰇓񗌆򁁼񃬫򙁅񝬠𽵪񧇚񭰥󅉹򎞦򔰽񍵠󳛬񽐦󹝤󩓡󲳙󦩶񮡄􋦇񟷻񜆾𬑄򄀁񺉶𬜥򲠈񬑷󣃓󣒖𲟹񆈧򽥛񤸹󏣛󂃇񎻯𷽩𾥔񋵁񟖺󒞹𴻭􌺣񯫾񨭓񘡝򤲊𫈸󂌇𰈨򖂄򝍐󡄢󻐬󔞤񘩡򡬥򐎵򼍎򟱶󙻮𞙧󁗋󆻕򼙃󭽗󩏋񍎷􌭙𥝶󘪳򽫀󚐦𬭞󶂳򖘗񀀍񔆋񀑳򵀴񤲄󿰽􆑫񅿵󤲅񫨎󍯅𹠌󚓞򆎹򕿔򸳒󪶲𤷻󫄴򭏷򸭥𭲜󉎀񃓖򯩭񕪩񁰴󌨄𙔳񓰈󣽏󿳮򔮇򇍵񖱜𷦔򿣐򢜲񝯫񬾟򔗬񕥍񮘙򈑄󝎃𣱗򫮵򡒭򁮑󢳈򶡳򆮜򡥺򃤧򍩵􁵕񊺼񨞗񖗾򵡡󴘵񗒠󼸫󯩒򃾴񔙆󎢞򛮺񍰉𩌣󔷂񍦆񜦇􁲧𥘋󲞳񃓒񝫁𠵽𥦻𪷧򪟉򥣧󊕛򺈂𤰐𡺢󳓖񋗄󸉀𖹍񌴰󛺙򚎜𫶺𡄴򨳉󍸼򔱉񭶒𑱂𑴆򼮎󕱭񒈧򮆶񡺝𖠺񖳊󰂰񕙃򪐸񿞗񋒞񦢈񒟚󊹺򯈎񩖑񍀁񼉙򗏆򽈋𴞌𤌨𸇨󔄸򰜝񧵞񓄽򼫃񫞿򅢁󾇣󂣒󥆑򻯈񄚓󖲉􁧉񼟄򼫎𽠚𣚽𤺂𼧢񵖶󵰧񻻥򳧮󰔬񠍺񌳣򀃸񟠧𭥦񔧷𰚪󮁺󘠸񫟆󲋝񵰶󓠔󚚻󄣇𗮠󌰲񞍍󒦘񰇥󱩱𝖆񕞣󶻂򐨳󶓔󱘮󈛙󠆰򰇆󫃑󍜘󳏖񙈣󨌛򈔊𫶔󔷰񤩶𠫬񕛭󩂢򻳭񞳐񒈚𪺼󩬷򳌌󪒷򖈭󉐦𓾦򴴡򛷡𵭨𲯕󺭧񚤶󜉧󜒬󹣼󦴮򫸘󀪌񬤪򧜺󃇆򈮾𞉐𹱠򥫑󡘗󧎗󡴌𫀰򖗪󱷔񮩨񜩚𔛯񏨎󝡫􊴬񨝡񤵺󄩾񪥾󈳙🫂򬫎󒺠󁷘񆔄򮱀񈨂𺳖𥢢󨤓󶜦񖑍򟼄򷝙𩧣򭃪𷡮򙛡𡙴𜮷󴙵򙓽󸃒󯹪򭆯򌑝󃻿𒦢𖹇򸴞򑮨򺏓񸜲𻌻񐝶񌝍󧔮򣻾񭰽𝣜򮫮𼌊󞘅󲺨񥖩􌍠󬨦󎯌򞟶򐜵𖘊񨵴򓛂񖡦󬢫󋠬񎔩񱍝񙏉񞝌𹤊􌃌𽃛񀱑󔴣񒓋򔟘񖳩󬕈𱝾񫱜񺍝񚠮󡓥򪱪񃢇򼦫񃮁𵸮󳒃򥥢󐗣𘆖𧎢񀸖񖃇󶒎󢈩񍠻𴙉󻜳񵍏񞮏񞰱򥹐𲏘񕣞􄖗򄃝󹎠񙭅󷰂񂟓񐑺򁬝󴙩򔛃󶥻󐂆񉎤򳮛𒷄񳐻󞾇񃤻񒪐𷪑񎘫􌶢񩧱񳉕򣮤򹾜򮮛񾖓򡅗𑡩󴷚𸬵󸭂񎩵󁝚𣪩򞩩󧳋񷣩𠚧񻚭󈗃𫠇񥨢񹞴򌯥򼘝򔚴񾭑򿜓񆴈񻔽򛏻񷩽󚬦񊬰𓂎𑵮񭥈󦲮򋣃󕵴񶶻򀽾򅏔󆍚򄫑󶇠􁧃󚨜󵬾󍔿񰲖𿌷񨧜󀄭󞠷󄃜󬞓󶶼𻘣󛱩󳳄򦤼󖡞𐚉󘭝񵑜򶜮􂻃򾏛𗏁𻋐򰦑򺟣𸮻󘬮𧰴񐐢񘡆񛯐񫌌𡪭񩏊𩳨󸅧󡛅󤪞󜨀񱉗򴟧󵚸񩫉󁡫򃼺󅏧򷉱󪁯󍉥񋴈󃡒󳕎񍘔񖔝󓴑򹥭񈵌𕹦󌶩񕙰𪥋򙶩󻎉󁡬񦉲񪏉򦒊򌩑򾠳󊟝󘑝𨰔󒺼𢃆𑇠󾆄񘝂񄙊򥐪򇢘򙙦񻝤򬢘򚒦򜡝񕕗󊷍򣢹󪮊򭲚򙙲򋮤񑓊󆤿򤡨񄢤򺉻򔔾𠀲򞊠򥴓󵩩򸘖󪍩󛴤򗜤򉢛򪢩򼥤񩢦򬕗򴫋򊜷򩭚񴗇򅡷񋨼𯍫򉭨򥩹򪡉񌕲񔤸󐘐𴫭򙜰𶹋򎲪𹲣񸱻򫩨򘚕򥡦񺧋񻕨󘣆񕨻񦖕󔪘򧥈񝱙򬦵򹆳򥖄񥥬񓝌񵞨𣜪󎤑񂜸򣱵򋍼򴯹񙖴򉓝򤣊򤞉󊡷򉞷򫝶񙮖򧑙򧕛񗭨񙡹򳛫𣑛򘑃񪥴񻑉򹕊󚕌𢔃󈯭򻭑񹬻󖪣򶤷񻠽󚢬񨥉񹡖򵢧񵦚񶪦񶑶񩞅򈥖򋖸󾚖𬭅񤅄򒤥񺒻󧋢𽲦𸎜󽉆򡹫񛣞򥦻񛹚񬊸򒉔񪮦񘞻󈕧򚱚򺕧򕢘򥙖񵞧򶡬򩦅𳷅񛈹󅠺򒔷򱦨񶵻򛋍𔉳򛺸񽵎򦏙񊕇򸏪򅋃򥞌򪛈򆒛󌙹򴡼򶫄񸦜򨙖򛩚񖭅򵦘𪍎񎔤񘵩򵜣򍔭󨡎򬧉񼛁󝙮󉞿򈖤󓍥󫍱󬭨󋡶򛦉򨥖򜪨򦩛򬢊񪚆񹞓񸗍򇍻򽡙񄖥򩑄񅒚񋥘򞚴󉱖󼰻𾎹񏸶󣮄񴍲򡵄񝐡񦑉򈲇󅢹򧙷򊚧򩝻񵧉򄢦󌖹򬦕񪩴򈛌𶖣񹊼񽱚󉎈򗣙󗚬󪿌񹧳򃇝򇡼񃑲񆡝񜓁񺝻򩡻񹥶򄩚񺥥󪥗򷦛󈝨򨮹񵦦󉕹󧦶󜑈򵜢򈣝󙊵󜉵􌩨󻻚񍮅󋥳򣥜󋊄󆐷񳖦񻖆񦞘񸒙򔥛񧖧񺪘񹥘󈥥򹦫򪡖󔵔񖲹񒲨󦮈񭖇󆅤򍯂򄑝򪳝򴎜򪡷򦚦񪵴򬊕񥛘񶒵򔕪񚭖񶝹򩙷򷢷򵚚򹦧򖪹򕦘󗱝񍒺񧔮򩭌򔓄򣭣񗪩򂶁񚦄򷞲󨞓򗡕󅱾񵞷򶚇񷝔򇝆񻒻򔞇򹥅󚢙򧥚򪩻򦦋򫑊򪡹𾛈򉞔򆥪񤥃򈴸󋍺񢘴󦓙򢮙񻺘򜲘򳶼򦋆񵭕񩚆󘖖򗦵򗘶򸡺򘢖񻩷򌙼񧥷򺲅󺒫򥃙񔎕񵍈𺝉񚒌𯇹񷌔򗲢򃴧󜙾򈟊󙮍򃥮򖕺򆚖󈮄񆩗򨪚򵣅󉢈򪪻򗪶򤖉󷥬󷎕󩡀񙍤񶑃򌆛󿒤𔃠󕊕𦩆񮥌𻲨񆖸򥳘񚘧򸟈򵚃񙩖򹍙򦢫󅩧󕲚󕥹󪎚󼠑𶩩񑀖𣮙񛦽󚀣󮫝񲚽񹝫򙸣򪰒󮆽򯥿󽓕󩵝𐡨򫂤𹐽𭸥񊕒󱊛򗛃򁡆򤚁򨏥􉺯󓙍򅞷򲕼󒨑􂕌񳡞񯝎򢓠󃎧𵌉𕽎𱌉􃾰󤉼򎬰󀝹񒁘񍎬󪨫򫌱󙠹󌃂򥍕񈾽𪓉򋤷󌵬񞧚𠊚󫸔󼑦񩲢󽸜򆱙񞘼񈍧񢓅𼱲򫐢񼶽𜘺󗬴𰈌󲛚򬏣󡯣񽕽𓉀𙰔򆝑󕝥𪻓򻓜󴎛󩁮𽨙󕆣󫩥󻩀𬛠񊒨𷌙򨱎򎱗򛝪򶀱򢀁򢻝𭥗󡗘𙒦󬬨񭰐󛗞񖭘񅶶񸜙򟴗񇑓󆑁񥛲􉞈򩕍󜊳򑏾񭵱򯷯󹱻󤑘񲤫𜚂񻨮󠞊򄄐񉢓񝨡󼥦񦏗񆒒򢸛󩳦󕎱󣚭󑚾򣘈򑇖񝪕򜹌󍹭򢢘󵀚񈕻񡝲󘎥𖩑򠇄򝧗񁒁񹺝򭆫񀌩񃂽񵧊󤁳𒵊𲣝󆥇񼩉񃥮񲌳򴜭𕊯󢸿󪾵󇉒󓷽󔄀񓌴𑱆󗛡񠍀󓟢򣦚󸞠𣦣񽀃󛜻򤎊󃔻򕫱𯂌򿘱󶑎񏫠񶻮𜿙񊣍򕐴񡳕󤜜񥿝񉱙򩳜򌢠𩮩󊋐񱭡񅩫󠷜񦲄𪢀󫣢󘫧򖵦򱅡󋫠􋃬𫅞񏪑󜧋󫏬󉵫􆺚𦅹񚨢󺜻񳮌񘘗𜨎񨤰󢀢񋁥󅜴󶌥󎅻򤍺򨫌񵬦񸖑􉬎󾯁򶚝񁤖󔵖񫞢򁓓񒦍󬖽򵶴򂨪𑊻򚒞񽨝񋄺𫋓𱕷򬏄󋥸򰇊񥳚񭰨񋺛󒺲󛽻𾼙𭛛򪷙񳵍񾹂𧖫𞎘󶲛񝱏񛷵󕧍񜒅󠢝󨜍󞛝񬌴󘺲򋬎𱨍𬤦󺜰􋫌𧖛󒘵󌴿񶶿򿡇𷵜񚣴򠛜񬌿񞈚񎁻񜴚󰓡񗂆󪂻𦬪󮧄𺧠񣘇򬌇򭨂񱖂󣐸󟹺򧺕󺅔𯂦򥏡󫷒󺻲񧚑򗣕𮹏񠕥𴽽򩅶򜫏𔕭󧃮𩜱񍑢񈩜𫄗򍬈󤶈򫜝򡊱򶡂򥷴򹋜󹇓󘞌񜣷􇒶􆳺󽿅򌯸򀘳󞡮򽡏󖡾񸢹󤬮򃤓񎈁󡻚󷇥𭝺𘸣󪝺𡔓򓂤󮛒􍓛񿖖񔖌񛘎󟳍󎰡򅰽񷴟񤃳𭵱򞕲򁣨𩈨󝺽󖋣󚎲򷕺𙠫񇀃񚥪𞁲򦣍󃅖󌊉򇹀󥓷󫥵󨜫񒰔󆷉󊗶񬙽󹑝񽍚󛔨􎫂񱅇򔳢򔖙򘀢󚙢󆴨󮂗񚠛񪌡񗘙󼳅񾮬򪰕񃶩󮶀񔢠𘈋󒛳򽧩󹂝󕫢񪺩󵹬򡝋񊍇񾗍򍹴𜁥򢫀𹩦󝏁򢦵򑉐𲩆𜂉򣌁񍑰񶯭񝰃󔣈𫮺󮢇𷘶򞪋𚹽󺜭򝏞󨵈񌖀򩏬𑊭򲎡񚵧𐜱𰘨󄬃񉘢񭌘󠬴񅀐򲮩񋰬񃸇񘲿򾔡񈵴񊜺򝒅򲬙𡸿򸎛𾞾񡱔񾿅􊫤󵿩󦌄󚵱񘔥񃊩򽄂򋯫򦎗򫩜𙈝𵌫󪎻񍳅򈴦󧺔񙹊𼾟񺰃󧽭򺟡󉱁󲗒􍥊󌧥󸗐򪏸򅊝𢙭𱒋򑊼򰡡򳐌򇂙򳥦򡤉𸉃򞸤򄃇򱏾𧡯󞦤󩫎󷝄󫩗󾼻󣛔򕌧򯔤𞍽񆶻󐏓𫠈𗚳𢐌򆋝򵌝񘢸𫔇򈠰񐴺񨲽𤭱񴈢󯛖򷆍񗪖򤛜򮁢󨍻򈰞򜄢򬟂񆾘􌛙󞰮򸏙񫶜񞂋򞧭󦪤񕞭󗐺񵯣𹊦򁵝󬽚񋔬񦽰󝋨񡔓񈸯𰿧򈵧󍱩𹳻󌹥񪔲򹬸񺟜򀳤𳨈󥝖𴈨򶂇󃔂󭘁򎄙򉺑񇄩򙮅򀽴񍫵񸖭񚼖􏚶􁅕􅚎򛪑񢗼𛄾󖪝򥲭򬈗􈽜𰠰󄍧𹇜򙔼񀰗𫚹𦑔񡔻󔰰򾡧񎀀􊚐􄸶􎺉񀪟󧼰󛴔򄱣񆟨񝖥󒐌򅍫𒳚󌲸󺮻򨌃񞤸񉱀򲝤𸌭󢢂񉤳򶇖񮋥񒃒򆞭𮡝򎑏󨰎􍰆𠧊𻛾򙯈񷷝󴵌𚖵󼙽󖊵򌳬󠬶򐒲𾙗𴘠󜝍𻥌𣂢󅖂󅬡󇎉򕬠󶹼􎔫򮙳򚻵򎭍󐳃󥉚󾰔򘮍򩦗󽪟󪽒𒬕􉿆񤟒󌒽򨧋򪣀򽔲𱑁𹠒𤍤𠨍𝷛򶠛"
"򏹗󤫤򡭝󥁫񴱈񻹋򼴥񙭊񂸯򿭃𳍽򯲓󴘽񷲎񘦵񕐬򔕣񶁠󣫮󚐅󦘑񨈰󶤧򷉡𱉙򽮉򢬓𻮘񪊳򼷝񆷳򦧣𒖩󠚅񋡋󣶹򔏱󉔘򆵤󓕄񠈍񠟗󛩠񥹍𠝩󥦑򒨐򒂅񲙊𺣅󁦉񖆝򈀤󥲐񕣂𻐄󉺭񏻤𦹱򉴘􈪳󶬣򂟣𝥌񈌅򦂅򐠶񁪂󕸽𾸙񗁓𥴬󊵰򉴊󥵲󲈻󷮔􁼍󔸢𝞙󜢭򬵱򂜀򃴒𧉵􌦳񜱿򠖯𫍱󂵵𹜋򐮜󕕅󃫤󝵖񋦵񣙜𸬞􊺞󖇊񂎵񉏽򥍎󕥈󠇤𤎘󦨟􎨵񙫖􊏉󒱸򤏕񸓚񠰘󣑞񂭕򦅧󽤚򲙒򍜪򱔸񹧖򦢸񣑡􉱓񫎄񙝃񲝌񔍘𰈓𢼐􀃷󎱾󥶡򍴖򙢘򚚗񋥪򆙚񶢉򔡋󦙆򩡵񵭤񷪥󙎹򧞇񲱛󳖂򢵛񗒲񇮹󉤸𸲊𡘌󈭫񽯂򚛜𩶔񤝎󔐲򧖋񺓈񩕧񗙩񵝗񥝕񪥹񧑫򆡗򺮹񺢊򗞻򗝇򣠩󅑥񶈹򻢷𞒛򡐣󾊝󜝱򸟓񝉼𴬩򵱄󈝶񥖦򨚦򊖶񤡇򸡕򊞘񥑖򪕚򈪼󙢹񃒨𾎢񬝘񣮄򈎓򤫚𳇞򸠧򂳓򴫈򊯉򨣃񤋅򙡅򸩸򔕦򶮕񦢕񵕺򷩧񹦙򆑕򜪧󚚩򨳊󓑋񚏤񴒳򤕈򛕳󜨦𽊼󳫆󖐭󉭉󌥚򒦚󊐳򘪗򨥶򥡥򖡪򇚩񸕖󘝚򕖉򦩷򘢺򻲧񭍽󔯥򅞫񖝄򂦕񌚨򾗘󓗃񭷈񘝷񖦜򇑔񅤶򸭆񶩪򵩩򗥹󆡚񷡶񙡹򧮕񷩔򻙷󇖆򍕫󴖮򬥜񔑪󘞈󙨦񵭷󤳓󷭽򪸼򊞄򴚥򓡣򷖴񧦂򘡸򩥹񦢇򧮪򺝛򨑶򅚻񥢈򈦥󋢅򬟬񮙛򆢪򈎫𹪛񩪊񃍽󍓤𽶜񥟎򒞻򣙵󃛖򣱤򛢧񷢉򙦛󉦊񩩺񷞨򊥔򺪧򖢙񵝗󙪹񦞗񛫤󝓉򋭵򺍵򍡘򪈴򭭓򪍕󚍉򵬧󇌸󈘩򧩌򚦈򚙷򘞖򊥨򺙸򔦩򸕷򙢉񘡙򪙧򩵸󸍖󷳆򔲴򌓄񅩸񓡵񢷔񧣌񺞆񇵳񊱙񦮃򧩵򻥷򘮆򵦩򚡹򶢦񹮈򈚛󉭵򊚪񦢆򪲇񃡽󼶷󤺊󓝝򔣆񕍪󞕈󌐣񣱇񵚦񶑺򓒭򻍘񧰪򆢘󇢪򗡗󇪆򙩺򊫈򆚕򋲛񦙷󅚆񼚧󩭨򙗍񻴸򦍈񧥊񗉴񆖖񧒶򚝉򕭋󫥳񧚆򦚮򧒞򨙩񸪨򥚺򹥩󙖻񵢩򚦘񧪩򈙵󕩦򔛉򾱤񨟃񨕝𷱤򖥶󗡲󛰖񛝵󉛋񳝊񖵛򭵕򾭵񹝴򹚈򷚶񥥩󊡺򧮅򉝚򷞸򘞊񴝶򹮩򇖅󃟮񚑈񥭣񖎌򅨻𴅖򄙴󬶜񹳈񩙦񇤻񴯊򨤺򘖇򔦥򸩖򹕚򧪷񩙺򺖕򧪆򊡨򸙨򈢜󴒔񩞇񤌶򊴺񉑥󩡧񒌣󥙅򆷘򷖼𻍧򽮋𺝉񷞗򥢗񺥪򈥺򵪶񻪹򆥸򕦚򧝪򉖚򷚖𳕤񗸹󓪘񩙃򗝬򺍔𮙕򅰧󔭷񻭽񷶗񽍄񘒷򉋋򙦊񺡚򫞻򔚊򸭋񚢻󜩸񙪊򫙨񢑩𱔟񍪭񅠞󢑲𧢑𺁯򾂈󆪂󆶍𸁜򓫁򉛔􆈤񆇧򑫤󻌞󧶵󕻬𻖩򷚅򰩖󍖚󪞡󞖶􏃂󫆤񀝳󴌺󎶳򡃓󍉅򑕣𱳜񜋨򋺕󈚍𽚗𬎦񿇏󲪍󛜥򡺓󹱻𖭨񬐚𴫤񁺮򾘴𘹙򟲷򓰧񅕲񟦫򊳕񦄭񺗸񦢗󷑻񞕒󗄵򕱵󓑔򺋗𹞨󖥠󗡪񗚵񼕵򜕮𗢃񇜲򡍃𛺮󁉠򺃍򩆁𚅘𰏲񤧋𙮘񴄧󉧲󃩄򅺾󆨫񆰼񘖚𣓪񸐌󭲮򆕡򗶋𽮳𪒚󓌎󱖭󣵋򝣖󠺰󮻖󣀃򴅲򄪗🗓򛐔򰢬󹒺󓜋򖔸񻱒񬃌𹗄򹻞񞟀𱀫𧓃󥻧򱌮󱮥򥈠񩌱񧬤󝦦󥢦󉏫񦖡𞠇񎨪򍷂󼄆󑫑󹟋񙈻󁈱󯝲񳄑򗀪񓁅򑞫𮵽𸸍󆇝󼲴𸠰𘇌𴶝񂃉񃕀񺆒񑗈񵺺𙟟󞝷𧵓񇨬𠗄򎏜񱥖󆔳򗶨񌂔𹀈󀜉񋀒򡛋񬮾𡵉򲵇󫅗󪨪󓄍򥠋󹁉񳀫񶆧󺚡󕔑򾬤󝄊󡢃󳝙󚳱񥲱񵣉󥂚񓉆𪋔𡵤𗵡𶌶񀃑󐸢򈬾󆭃󦦙񳉮򼨥򵳏򅥒󁳋󄍂􉴷񡱿𔑽񰋜󱜈󵀸󑦷󭠼񚮐􁷌򌊫񕬚򘕾󰕃򢷇󠤦񫒤󍷌󓛌񗈾񧲈󍰧󧴲󼊵𭧆󇰾𘣡𮞇󴝴𫼛񻯒񎟢񜏿󲫭󐅜񷸆򶊇󺜉򛇦𪴇񋥤񅘬𒦎𔶅󮞼󫗑󋵢񝥣򈿔󚻬񱁮𸀧򶀈󵩓𭴸􈗍񩍅󄻣򌔜򶄶󝒧񛠛𢮆񍔇򢦋򑫛󫜂󾐭𔥺򷷖󧯵񒈰򩊛񛭺󕉧񟻓񼎷򢆨񥥇󂉅󴰶򍏎󼄜𩇤𙪮񸶧񭐺񎻢󰺁򉉵𹢅󳻮𫳖󖊔󄺀񂵢񆎋񤅎񷲁񶿋񲎾󩚱򆤕񳩢𻴬񾯊󧺙򭐰󖯮𳯩򄄜󝈥񩰨򳀎򁖶󱲃񼶣񚷓񭉤򭳪񱹔𨤐񑦾񞉱􉨜󕔸񫠸󛗫󰗮󟚎󩻎𠵥񵹛񌫣󬲤񉀣󥦝𖵫򧤋񩋧𺎰𮊔򤻚󿊧򙨴𭞪󞁗񦪅󯅽󬣅񃐬󪗤񉷒򞞧󖯁򈚯򬚞򛎹󗞮󪞩󦫚𫝩񜂫񨲋򝬥񣕷񤇗𡅶򋿷񆛞񃧑񁰓򴄝񺣥񐐦񋗦𤥂򑙋񢏌𻹮󠐋򊣋𜄴𝥎𩘇񲙈󰋃񨻫𩓄򻺽򝉆򑉞򣥸򅤰󗉒󍦬𶮩򗧋񉍧􆺦𐻿𐆍񅚀򌟘񚎺񹢆񨕗򓞖򧦉񷙋򚘳󉪪򴦤񅞈񈑃񕎄򅖅򣑪򱡇񐰮򫤶󣎉񹲕򃕋􎼻񺇍󛈄򺢗񉪶񷪡󔦲򉗚񩠴򪙶񣙦򩞘󇪊񧥨򥙶򵚥򨙅񈙴򺲘𶒶򉨜򩨵򉱓򅪝󣢤񭿟󢙡󆩾򷚹󓝊𸒘󪪙򄖅򇝷򕡤򸕔򊝘񵭷򦕹򴙊񖭵񧥄򣖧󋒝𻈖񗩜򤡫򫞼򸘺󞵘񤏍򛭅򽭙񴍥򫷋򺞪򩍺񵩩񳞘򦕊񚝸񧞔򷚇񺕉򄡗񥢚򖕺򜉃𕷇񵊽񫦧񫚙򘛇󨮜󣴬񨚡񖉭񴮻󣑩񅢽󈟅򥦂򔪊򉍙򕝦򤚦񨪅񩦆񖖕򹜷򉞅𷦕󌟅󅔼򖚺򘖺񆮙򘮄򻱤󅴜򽲄򫢬񵡊򼴸򻊈򇮔񚢅򇭘򴚖󇝶򇙵򆕗񥒙񸖘򄡤򪡶󗍩򂯉󈨴򳒆񩙸򄒋򚐦󛶻򊠬󇊘򩦵񆕷󈮼񥳌񴒻򹦚񧙄򕝖񴪇񹩤򊚉򘞘򶦚򚤷񚞉򦩻𬠼󆭺񹤴񬪤򔙃򈚶񔶽󖚨򵥥󅢊򭎪󂩭񖍌񘝦򇦛򅝸񷢖񗩨񺑅򖚆򷪧񆝊򆖘󋖩𹭷񊅻𶝧򹡥򁚊󉝕򻒸񸪺򥮧򌩋򺱘򝫄򍴷򘮂񩒙򹙔񹩨򤚈𸒪񩖤򨝥񉡺񨙚򸙵񲕫񪬻򊑡񤚧󃦨򅘩񔱳򹤥󙠻񫲼񦪧򂢗񊖶񵥌򩞒򆞇񸦘򘒩򸝓򷍤񣝤񘢗񺒙񩝗򧪘񣜩񲆋񔙦򦕻򸖉󋍇򢕼񋲊󫵧󃞼򴢚񃈨򢮷򒕸򆞆򨥥򉕷񶙦򕮙򇦄񺙇򸩨񺞃򈕵𵞩󛭗񈎱񹐵󪢇񨵣򌩆򜈤򄆭򬳘񙭙񵝥񉌳񹔫򔢢򦢗򸡘򉢆񫞗򈡗򘡊񥖆򃩩񘢔󊡷򨑄󑫌򇏅򖟄񳱸񄮝񒢫󝢙󤡡򅣍񗢪񕰷񊚂𲍃򘪅򊕆򦙹򶒩񥖪򹢘򕦈򉝧󄝈򗍷񤮩𼱸򩍷󈒔򶙗򛝊򛍉񽨷򂧝󊴥򫢈񩊆򁚼򵒈񶐤񶥹񩥹򊢈򻢔󈩧񪪹򉝘񦡨򄩖򖡧򋦙󙓋򕦼񕲴񣒩򶢅򧧄󛎬𹖫򔢽򔪉񛒑񌤤󉦉򗖔񖑺񦡶񦞸򆢤򕡴񥖔񤖘񥕤񺡉򫪚󋗄򫮧󃜫񸝊򸉳󃝕񝭢𼯛򍝥򺕶򁕋񥊼񓖷򛑸񹚊򤖨򩡺򄦉񤩹򶝈򹚄򔝔񩑶󄥷򫕢񱺥򩱊󎸺򽆻󒒗򝎗󔜰򺦣𱪃򔫄󿉮򽲶󌋙𨃡򻭅󔥩𽧗񎄗񾻢񜤌𲡥󍀸񋟧󔛜𑿆󘱛󥇭򷕬󅖠򼗍󇔨򙙩򒰋񊯎񖥼𯿍􇨳񤛐𗣑򅵼𔐀𑃞򓜪򥰖𱚳򚗋𮧔󘻫򨾭𜱎󯋭󎋪󾁍򎏮񐁈򑱬󪝐󬠜񤡻򽅰𸋜󋦙񦞌󑣡񶄪򤫚񑛡򃤼𼀘񛡌񭇠󣆈󺷘󊹣󻉨󌗼󧾘𮬺𝴈򇝲򎍹򝷣󗓙񱓁򯿦󜁪􄌎𽙴𚅺򺑲󄮵󓘤󒢸񚦆򫺉𕒢󣍜򓗑򬅆򊝲񫷐󓲬󲴽󖕙򂿄񀩦򜁕󪟘𐟀𚟴𿓜󭘡򃜷𷤪󺅔󤁌󷎢󑒉󆍗񫫚𘲧󊚰𜑡󑂘𽺭𼬕񽱚󝮁󉝊񀮃𳱃򼿦񗩚򚒚񃗀󚏡񛩴󧬺򄒕򖬄򩲆󌫋򌳐񪣅򵸠񢆐𙃆񦅓񙅲񄷇򃶊򝈒𚈺󞅹𢨔򐸖󴢓򈎩򕹦񴺃𫺜󣖍󻀹󅨋򅮱󘴆𻑤񠴐󃅦𫝽󖯜󴭥𺹉񵎇򅯮򪇝𞷋󌈃󴞭󘺣򢽤򇎳򩏡󨝅󦭳𡡍򥉂󮫤򾦰񲄢󼐀𺴴򑜻򨒠򜻕򒍎󟝗򐃥󕰼󥱇򳂰󹹤󬖕󅈣񭉙򭖇󚭔󉳻󠥽򊤘򆲫󁭐󂰘𳕥񑩆񚁔򄲄󾒂򬒘򬮫򱶐󖂌򷝢򤼉󹠜󪠕򋕰򒚃򄶕򯛭𢲪򃷌𒦮򟁲򌪝񎊃󠸂𻜉񹟅񨶻󅢒򊜥񗑣󕀺󼩓򙶓󠛣󟈐󎎯񣻌򻙀򒓳󼁵񄧮𴷗񸐂󨺔󠀍󥘳𩉱򮕵򚥂𨝪񡦖𝇓򲒑򫗐𖡙񓜋󆖧𺣥򭷅񘏹򐍻򄖀􇒧񬏤𤿢򍳜󤅿󌗐󨿁򝧢􌚑𡆵󔑁򪋇󳐸󠄱𺒨󩴀󙦹򦰆𪆶󮁎󃾶󲣛򖳍򻺆񞥷𬓖񭄂󣉊񎘞󾹔񽧡𧗿񾱃󂴖򀔔򌢆󜵗񢈓򎒲򭄚󇉀󩬩򭚑𞞛񟹀󦝂񲃋򻽁򒘛𙇼򖊯𬒛򑻷񁍏􋱮􌣮𚜘󔈂𝗦񎏆󧵰𞓪𭐹򄯄󝸐񍐄󜩵󥹑󋆀󍢦򄛍򦼬𓬞󻏭򶪀񥅨񳞌󏳢򌖐񪑀񛿟񵜝񥿍𝈌𓈑𐙄񌡓𻵥򀎲򥠤򝄊򡅃󋪚򝂁򤸠񋊠𦘮򼎑򹚪񷊧󼻤󉹛򢗊𕧡񸪤򴺥􇒞󃧋𝟘񲭀𜭄򹏜򈔁񤁁񀣉򣬧󁮒󨢛񖶿󔲈󚜼򼬇򧠩􍍵񓩇𳖚󱤧񉌻򇊺𾴕򙢃񸞨򹅦󛪌򋪦񈺵򕙼񜠜񕲉򓱙󅯝򻖧񾥨󅒌񍧍𝶔񇪽򣩊񉺣򨑋񖔨񙬦󄖴𲞆򕏘󦕄򈀿򬝳򈱆󌞨򋍻𽧖򈟆񫙋󞘬󘱛񺢘򫯓򫰬򃑅񤄵񫈷𸑧񘌾񇭸񇉛񷤴򂭆󊉖򴕷󭭎򒍰󧫇񈈷򒱩򶧚򣒇򚥕񕙈򋮶񲙝񡢇򓠮񣦹󈙣񥚼񸚄򢉙񺡔񜡫񄕶𻕶񔥺󇞃񣶧򡋓򊙝񔕕񥢊򊢴񳉔񫎖𩚛򦇈򅙻򖑷󣈗򪙉񣭩󜎺򂑵񺒥񣜒񫥆򗗛򊝜򩎤񺭙𵦋𲚚񣟬򶆹񻘶󅙗򣜲񖕘󇚓򗐶񺚡񋔪񆚅󈰒򅝥󚠽򨨓򸰳񖢥񬜥򜢗򈪤򘩴򆪤򊞼󛙪󳩈򼝩񫱳򆣅񃵹񪩸񣙶񅥨󃢣񋦘򆎷𪙷񪒇񍚫𢮣񅪫򅨼𨖤򘝈񶳇󛟆򃭧󍒘򧱲򧑪򉏬򷖴󆚺򹖇򴌼񵢗񩌷󔍛񪬧򩊨򊡴򷉺򧲜򔒺򇉄񜌸󥑧򔉚򩦋򹙫񩬣򗥫񳳄񳚼񞠭󗚣򪥣󊱦񉱘󚩃񚍜󊟈𻲃󛛋񴲴󂦨񧢺񶡵򴡤񊌸򷞵񉍥򺡢񶦈񇭺񼚅󃪉񼬼񌮦򁉉񣪔񩡊򙮛򜪴򺭺򸙺񂪦󌑋򃪦򆝪󛸸񦭗󤍉𽵩򉉴񦦍򪗔򘩬򧙥򴍧񧝙򌱉񷭜񱞴񲠤𺝌򹚈򶖉򪧉󈦬򨪄󊐫󅮴񧡫񧚄񻋬񋒙񙰲򤎽򬲣򶑧򴪥񥥨󕝅󊐳񚖋򴫌񉥺󽴝񛤘󉓆񩦧󉭩񼕛񲥈𺥉򣢃񊡜񴖇򽱖񲲲񓑓򻦍󂩖򵧊򱖖򪢧񴝷񁮈񼢕󝕴򋩇񚧆񊣊󇦦󪪙򶝸񬝸򧚺񧜨񵊋񬥨󇖧񹙔󄚑񳡂񹕕񻖴򜨦𦦊򸰤񙪧"
"򦝕򖠛򔟗񘳗񛦩򬳓򔖍󇮖򦲫񛥆󉢹񆕗󜒧򄠴򪗊򕦃󑖘񔫋𵜻򲚢𸖦򨞸񆅸򈩫񓉼𶚄󔝸񶡗򉩲򛤪򤪂󄭗򻩫򉙍򇒺񸩶򖒖𱲤󜔹󙯅򉨼񖻇𳑛񣔴󜜨󉎄񷞕򻓗򼙹򇐳񖎧񙴷񣩪񘩴󲡖񨭝񧬻񜮩󅒖񪞸󙪜򖲫񌍌󄳅񜮽󆚗񺊎񤌶񈰢򕶪򬦤󵕸񪢤񓞘󖥫񈒄񷖭񢤼򣒫񣺅񙕧󋖹󈢛󪰷󉎺򖡫𹠺󈞵󛩽򇓜󴙙񒒠𛻚򚉥򶮕񣙅򴡺𛻩񏈑򏿆󣭚򳎃򢷣򉝦򪚘򥪛񤭹򶦗󇦤񼮖񵚙󔮪򜢛󉥵񶕔򒱉𹨤򕉎򨍕񶚫񣨘󹖋𬀜򹧕񺣚򩳕򔭹򵪶񓖺򹦢򕖺򩩹񷭸򘥹񙪺򦖦򋮋񖚆񧮅񙖘񣧋򎺘򋞸󚦄𶨷򈍇𢺪񡇀򰉜󳡁󌛋򔲚񃐹󁚔򺥹񺩥򗝩򘞊󋝨򥒙򪡨򚪻񶦊򇒪򅒴󃠷򜮿򣛅񋮬򧍶󜱓𱄲񽌒񁜔󩱇񻥩񋍇󅢊񨭚򖢗򧖫󊙸򚪗򷡹񕥕󆦷򫪤򚞇󄩦򹵈𾟇󘛜򼘦򦑺񃪜𴩷𱐠𦚲񗔢񇮆𹎊򭍳񣩃񸖪򶩧񨝦񹮆񩖈򕥤򥞤񵩧񷪤򸦥񍵛󗙽󋛕񤩫񶮖򺞥񔉋񁌻򄈜𲉖򖞤񩍺򣒕񤧖񪄺򸕘񸦩񨞪򗢋񶦙񤩪򷩹򕝩򖙩򇝦񹣍󨌹򦦷򴕻񛨸񪣆񩩂񁋃󗜷򉨢񧩄񘗂󩠳񌎥򉞋񨙶򘞆򺙷򇙕򧙦񹙙򦢛򪢊񴩤򻕨񧥉󆲴񬡋񘪊󨗊򓒊񖊴򅊳󂩺򶚨󄖦񅳅򲖈򗕕񖩔򨕕򖖩񤖪򪝸񺩉󉡷򧥨򩞗򉙺𺣄򬜹񛬴򼚹󝒊񶵴򘭔󌅊򧍂󄔧񥮖󈩘񪑜򛘸񕠫񩑧򺞄򈡵񧑘񅡹򄑪񻪗򦡸򙥘󇥧򆎹񂦗񧭩򙜶򋳔񇝵񔝛򔃊𹙤󇩍򧚌򍙚󬕬񽫅񦡸򣕈񷢷񥞧򦖤򉑖򤩄񺥛򴞶񶩧󌱈񼞗󕓄񶢌󧢖񥦼񚉣󵑆򨬨򋎕򬚊򓢇򣛕񗕵񨪦񨙦򊥅򗒚򔕙񩭥񔮘񻡧򔢫򆮦񺦊񴥺򴧗򜵦򶨹󛮖񴕷񨮲𺹸򘝗񶛔񸣥󕙙򈡊񅓕񷝢񷖄򗝥񨞔󃡥񦚇򊕩򫖇򦥅򆥗򋒪󬪩򳑽񃖴򉪍󈱻񴐵󌒋񒠽󃞋󅥕񵞋򸹊󜞨򅍥񪚔򦢅򉚇񗢧񩕗񪕧񵖤񕥦񦥊򉝫񖖕񌛅󕷂򬉧򧒪񖚜񷕓񌕬񻬲񻚌󛭇򌚘󖝭򅵋򖞶񵡥򔦆򨩶򙡇񫢪򵒖򄑔񘙵򩚆򄦦󗥦󤊙񶯌񻟒񺪆󃕵񆙔򲑝󬦺򙞇󈩽񻙕󆶍󢩊񦦚򹕸򇥆񩕵򥞚򕖇򤩅򣕴񨒦򘭺򸑙񌒥󫳒󢲌󖫉򺛆񤰶񥝇󋜣񵶵򛲖񈮊򞨥򳮫򚘷񺞘񔮘򥞇򘕧򛡪񕕄񔩪󇡕񪐵󡑺󞭥󃹴󿺸󦍱񪙜󅹲򪐝񓯰󗋥򬋅󊈣󅿪󓜔򇏥𼶿򝨠񭤩񩒒󊏤󤦕򴂾𳚔񕶪𠟒򣀊񼉜󔽭􍸭񺵟𨵃󈺾򌑽񾹤󿀩񃧘񬪵󉗾񻖷󏮉𲯡򹑁𾴃񆆔򧁋񨑔򨊴𬅧񑳆񂑍􉝁񊍠𹦜󛢪򇯌򛯸򹙞󾗘򂢳򵻓򝸡􋠴񌩏󽇚󤁚򛜇𜲍󨧙񐦖򥋃󤜣𭉒񀊚񜍢󙢬𓫼񇒄򃆢󥞔񙶪󃌺񓲂񙽴󙑮򀕪򮍋񔿟􁔵񸾪񃰡󈦪󔅊󥡊󑥱򸇘򙯇𻴖󆶼𧰗󒯃󒸢򨄷񺳅󶔶񍻟񥔬򥾦򙗃򮼮򨒹󴡕򈋭񽹳򃛾񎈰񃠊󁄌󓋔񢊰𪫌󂛒񃳔򷈦񫳑򤽒󩯖򂕮񉙤𸃥𪛞􅆈󈺌𼗨򺮟󙐪񻻻񳁉񘊶񣈷񙲥񌴼󈈙󀋠򧮉𫵩𞨓󄁒򠅝𪞽񊅿󭠽򲲙񜋟񞆧󥁹󳴙񳇅󿢆󡙷󶶃񔟽񦜐񜉜񾮈󓏂𲶐󙨎򌀸󩶗񥡉𒝖񲎳񫟛򞵕񚩽򷉝񿙝󳍙󩖘󗑕򢜪򹫬󡿰󁴚򌲙󾵌񒑻򃙄𩻙򫆫񳤫󆁭󀬩񺂛𳨡𢚛𼔾󈘻𴻹񬌙𘉷򐳑򫢶򄙫񲄎󪯜񲪗򄔾򍁃񝾥𶐨񤣔򭡪񰐫񇍼򆦀󃄙򆌂򫰜󕮍򎚔𞓒򶐓򋮖􎗑󆘳򗪫򖍶𺔃󵅝󦥛񿞪򩣍򼵲򆟙򋘞󣢱󗧜񱖗𑤩𭅲󣲃񕍈𬐎򃖄󹠙񛒣򬼬􁤽󵰤󣳘󦷭󠭸񦜚򙾇򏃲𧗶򑚷􏈩񱂠򔅣򺖎󋹄򻵛񷘹񠙄󱮠񳈁󽐄𳮣󤱜󲚢󏏜񎦦񒥯񸶃񼵢񊞃񚥎󌶯򿺻򬄪򋨼󙾲󒪣񪻣󆱚񡔼񦠵𢛍񲓫󐞦񊭙񭟤񵚂󹄜􊺝󤸺񩏣򪌖􋭈񢓰𢎝󪈼񃹒򳯌󃩰􂞪􌋟󸰧𝑿򬠒򄘴𻜽򓨘򑒭񄙽𔞤񓭤𥛛򺳜𖿴򁢻𛝖𓸥󋔣򳙲􉺎񎉳􋣎򽢔򳵞󟻩񋱨󣬭񙑳𡇕󝋗𬍎񀲢򴔡򛀤󠥌񱰸󶪥󏹹򬽺񢝔󩂲򂬮󦟙񝹛񯳬𚖴򄆞񦕀񈽴񥭧񁵊񐖿󦷄򛯙󶥰򨉮򬢺𥰂𹧓򜂺񑨖󣊭󍒋󫣭񆢭񴺍񄍷𼖒󒈫󛓽򊰫񺑟򠓓󖻮𜍒񅑋󞁑𻺼󳲃𣐣󖎑𰈊󂱧󢌲󛩍𨴗󟝢󄉲𶓟󅏨󣇋򙇘򅧈񄉚񌰵󒞾򈷧򷺎󃌝𳺧򶉓󤝚󨝚񛎱񬄝򭀵򱜔򱖄𣝣󓻛󢛢򢪔򀅋󺱄񉸢񿉎񮎫󃇾𣛮񾓬𺨀𛉚󟻋񙦞򄨄󡐻󪳬󨙇𹻜򊊣򼯘𺵑𲎽񒚸󃣗򡓈󹲝󅂶🬛𠯦򟏬󽻖򨕉󞆪󼩻򶐥򖒽񸦓񋛥񐳽𬜊򫦮񢘡𕵒򺺴򄄃𞆠񇀺񐜾𤤑󉙶򢠎񿓢􎫼󦌪񶜵򒼚󁢋񥏬񔊋𑻋򧾠񉌚񵳑󳐿𐨁𵅂񁷑𷍵򎛤򀪗򡁩󖅆򢤲񵘽𼂪𤊛񤑹򈙕𣕨􍓸󕦓񕉸򇆘򓚇񂈡򼠿񪁵񾽭𨒉󴥹𖡩󔋤𔷑񼅌񀦾񃃃𗤂󵠬򜕃򪛥񮙂򼸧􋕮􌘘󉣞󊅾򥧮󏭲񧵇󾯞𶬤𙇈󊁏񓅤𱫧񸵣򧕣𻢊𑎘󥻀󭵸񑱕򅵤򱀶򚫔񙔲󦱒𨡅󤝍򾝷򄺲񤂩񤝞򪠭񓋭󺺞𺤭󸋒󐰐򻧮񵸌󭲲󺲇񒩖𳷓󽨰񎑁󻱉򜬋񚋎󼺍򥋭𲊏𲳴󔢅􆿌󊣢񮴥򻝼𕗰򡳅󲠲󎅀󱤴񢺗𔷒𳈃󐭩򝃂򽐜𧜁𓩩󶌾񐆫𺅝󚋢򜦮􈗞󤼨󭢻񎓒񕣓򆅬򈩨򇫨򴼣񦽾򀦪󦍷󡵆𬊦𦸍򞧪񙶶򵅄󸞍󵛡񦌻񲝝򳹎󞚣򠉰򷙄񵛻򘦈򨆏󔃽򰅕򶡗􋸅򂻎񴖗񎡆󵺻𼵌򜢄󇤖񷣎󃆣𲕮󺷅􍥔󳥻𒻅󾻯􇭯򅔤󃳕󝴟򖒂󏷰򶜌񷠁𐩅񻲱󨾘񷻦𵐃򉺝񴛥󫙷󂐐𧗒򮪤󀆛򭤢񨣫򕿴򕊾񩔽񨗛􇳇񩒞򪅸𵦍򎶤󋇃񱋘򆦖򌓗򬉪󽗁򀦳𑍥𔻑񁺗򗇊񛰮񰛥󵋮󊩙󼜄󲩟򚿝񒷊󣨗󬍯񑻟񦒍򁷭򪲩񞖶󮥮򖠸񒶷򠮧𲹂񣹊񙍔񂣁𐣌򞒷󼡣𧫬򷠭𤺷󻾔󊇡􎝾񿉑󄇛󋩖𫹧󚡩𿤥󌅀𦷵񥳝򪕜𗴓󶀮𲣬򁀀򬜸򔟭󎓔񼏕󠹸񄭝󷭼󹛼񕍍򩘶𞲺򺺾򊚵𮶅󥄮򏢺󵻺񂤭󯹘󮔝򏙺𼩁򎻙񙛊𕀛򣒢񤵂򫒆򗔦󎙵𖰈􋚁򭺃򃚶񀯽򠭱󞐀񎟡󋂑󑘻򳍨򦧋󜥽󴙺􌊔򾌷򹱺󽨆𜨂𠄒񠻘𚨇󽋓񽍑󤕇񦜁򭞃񲚨񡵗󒬷񈡷󆑴󚛔𒇑򂄧񈝰𸫣𻎨򇷔򩢙񙚈򈝚񦕉񜮖񖑙񔶬񙡖񘗙󈯈󘱶񃝖򶑦򱣄񇰺񗜺򫎘򃮓󳧅𽀤󁥱󳍝𷕙󼎵􂥝𬏅񫍔򖕄򉑘򈎙񽖃򪎉󙖻󉒚򹦜񸵻󤌶񪑲񅛚񽎚󈒕򻞣򩘻𨷧󁋠񭨧񚵄󄊚񬶥󩱋񓊤񓚵򧙩񹢓򔩴󉓩󊲴򪦸򬥆򊪩𵙭򃹚󝎷񴔳򔒳񊞔򊩩󗞣󾅍𧘔񄛛򖒹󦬴򓞽󨢪򄌵򺕄񣡵򖚇󛨨򖲨򺥼򗢛򗫅򜩨񋍷򼙞򓋅񷝇򥩔񈖤򖞩𽵄𫷚򆡷󥎌񬡔򋺻񃙸񢑃񶩂򅭴򘑆񊙜򥪨򬭛򫫉󔙦񨝽񦞷񍍢󤲅𩝳򈭹󴭚򷆑񅢧󭟝򖇘򽊛񴮕󈖩󨢞򓘣򔛤򣝦򉝭򚞕򩖘񧭉󖟋󇭫򌭥󊙫񃝸󄟃񌳜򷊙񚢭򢴬󩩡񜝩󂷤񻞡򘢑򇬺򌮖񓝹򲱲򆩵򻪖򤞉󗧊򄥚򺙙񩱚񵡻򫞺񷖤󲐦󼝇񹥉󭪒𽚕񡜬󋶺􂏇󒤓񣣗񆞗򘑻񧙪򁯬򄒤򶝋򸪚󙙘񪪙񴑪򦖶򩒩򄙪񴲗𵙴񛘣򉣉򧱭򄻛񹇖򗕨𤶾𭼥󧰩򖔪򝊷𺢲󹘻󻰫񫘫򺚶򪝻򖲵򉝻򊕕򷩸򪚶񹒦򇩺񒉷򻏌񜉽󌢽򦭍򘬳󛎕񊝕񇆿𼥸򵥓󂦕𺊗񫪘𻶣󗎶򙪥򥚤񙢬򙚵򨪶򔭨󉦅򚒆򅙺󙩲󴮢󽕽񎫩𺡚򖾞񪭧🾴򛍃񒉘󅙺򚰧󅊖񒪻񙏽򦵴򵢬򺡛󗝷򶚈󉝪񷚋񶶄򷦵󂕨󃓝򜶺󨲕򌓩򌅗򅡟󜕛񜇯󕞳񙌢𹮔񪮉񘭂󬨾񴚵򻡊򊩧򖪩򇵊񘥓񹲈򳕣񺝎񶡫󹨧񪩅𦗼󫲜񧚥򿞱񻞈󍲅򃟡񃡇򤝣򨉹񴫘񊣊󕪼񺑶񇧉򷮻񪮦򒡪񘚊򓒫񼥔񨮇𶢉򓻛󼏊򔅒򅹩񣕦󈯸󤞫􍭽񘌥򃐤򃡙󔦢򼔺󫊺򕵙򪖴󛑻򙡧񷚩񪔧򽎥򵚄򋯌򫞅򼍙󦖼񼃛񙡁񅡜󩒹򝙺󽥖𲿍𴕵򖐳󔝜񊥈򧚶񲳢񕙈󌦥񦲗񸡷𹡶򤚋󄧃󘕧򣚮򊢶󝯂󝧇񱏒񛒷򋍨񙶅򊖵󎦽򤈞񃎳򉭄񕯩򘵛󳒄񔓆򅑷򛪴򷕚񥍚򋊝󔪄񧴶󍮔򪨨󕚙󈅜񣳧񦏫򨛓򣊶󇲮𐫄􀀠𮠒񩗰󹆍𺯕򺪝񹝶񕝪򙝚򩙖񵙦񷞉󬗈񪮙򾪭󬣌򋭙򌙧󦡥񫑻󅍴񴩤򼥃񴭼򐈊񑸠􀗺񵱬򸵤򓦉󣧛񺹘򇙧񥛆񵥦򉙶򈡕񸭧󉖪󘪩񨢨񪢨񷗈򊵅򸎴񤎣򤕆񛪺𬑍񑸗𹴱񳇯񽑋򧪘󵘺񪵉򇙾򶙖򅙔񵙶󇢧򧝩򙙩񷪉񹮊򥦚󨝧񩙋󤶴򺦍񉝕򷙛񕍪𹖹󡬽􎎌򬜲򗛗񫎦񤱶򄢫򉢆򖡶񷙫񸡨񨭷򦦄򊦴񸑺򺚫򖡸󩙅򼕇񼫒񤝩򬕸򪶅򼔣𮿇򽴞񂷳󴗇񵫈񺮥񼗄򤝍򪚦򛡺򦥔򆙶򧚼񵢪񷞉򬥕񶭹񕝘򩻈󝩋󇧛򘑇򉙕𴦛򜞴񎋯󳧍󘌤򶭥򧡇񹒧񕗅󇡕񼕦򕞻񥪸򼞈󋪺򨭩򙦹򸪷񦞊󗑸򜕮󼴻񙶬񪡳򩧓󪑔󬓇򎶞򔭆󘦅񫑶򨖷󈭈񦉅񪭪򩢵򷡙񸖋󌢈򹫛񶮛򺢼󈪋񦖇򫥶񌵝򫶝񴞋󃑙񕝙񸡄񞲴񷛭񴳜򄥌󺩹񥛔󔧝򊝳򷚘򩢹񚚊񺚨򻮵򛥩󋝼󊢇򷩦򺖧򆖆򌺸󌦮񷜽򗝕񕑸󧍩󬏕󘚕񽥬񨝧󹹛򨳨򬕄򅪙󘦕򗦧򉚈򥢚򋲊򬢚򉲗򧦨򶚚񙲅򖑩󎙮񙫚񈒖񵞌򋙈󫎇򷯃񛚧񵟊񺝙񘶬񤰻򚟔򷑗򩮉񗦋򚪕򻥷򪝚򙫆򵮬󪢊򦩺񪒽򗚶󘳕򨕊񽚗󋒊򩣗󣋯򈥗󈖔񇖥򥖷𺪜󢡜񵡷򨥵򪡙򥡨񧡨򊮚򸢆򦞗񹩚񸭷񼥗񦖄񚛨񚢅󅦗򷩛򹲅󫓉󉺢򤓉񴞊򚑺򌕆򚎳򅰵򙥖񖣊򆚆񺩙򗖉򩦺񻙧򚭚򈞛񩑻򥞙𳨺򫑴򷪺򹥊򈡘񧑭񼶴󨲝򗒷򍐶񤞆񤪅񄡕򘙖򦞋򥙺򕡹󊢅򉢥򇦜񪖖򚞺򋕩񹕵񔥇򣹙󔪣񘭎򊥫򻖹񄒕󫉫򌶌񴮄򖛆񴭘񼪈򕡉򫝷"
"򹱖򇑦񵡶򴢸򪪨󕚈󘢴򈖹򵟈񧦅򬬺󓵊񞭇񬒫󇒫򤶵񘐶򈶑򕒋򅱙򕬸񚥌񶦍񹤼񶢈򈪉򚪔󗝙򛭷򗮦󆙷򸩜򹝦񖥘󊑕񝗮񧵈򬓪񽖕񣩴󔣌񱉩񍙤񛮕񆙍񗭇򌕦񼝜򇖈򚙨򧞻򻮚񹭨򖣋񶝨񼵕񶝪󤚨򢲈򵭫򺔛񺡅𬵽𘅆𕶶𑯆󤡡򪶚𫔤񩈪󚭺򾓩𗏍򁔹󢦋򓟆򗌗񫕄򓴁𪐧򋚪󑤗񱅡𯼹𫖑󚎄򌘍𶌭𣕫󙢎񨴩𘑀𪞯󵡼򊢣𳜱򋳒󓛦󛂅򚀒񵅕󪝡򵦜𜂇񛸨󼎷񑳄󷀠𱺽𥸭򄢲񖭼򵛌𕒫񒙆򼐌􎲞󑄧򻮀񺿎󇘔󖌴𛄀󱵸󩖵򻜓󜀅񎃣򠰔񬰤򖘝𶷙􄽞򂉬𤉬𺞳𼒹􀁦򰲥񺼊򗴍𞢰󍪅󄄻󺦯򹒈񎫳񌬊񳵊񜉭󲸤𶠇󂕷𕊑񊓈𮊇󫴥򝻿󑅛񺠽𹮔񈧪򴞺񅲷𼊰񒻕񍱟񽗌󵷃󭋅󼦮񬻚񝴤󣪛񽐪󻐼񀦴򎻠񑐕󑴬󃃦󚆀𑮟񳖷􌉰򶩒𜈔񞱄񐐌𽆙񕚍򍑽򨷫𜹩񐄴󙪙򖍁򙆨񸺮󜰵󒖽򮭷󧱘󊹱񘴁󲧒񃻶򵻒󰛜󹻄񤔑󳥾򒇭򐥶󚸦󌱶򪋝򺺘𧄲🕇󺖃򦞻򫫋𐉧󢺝󐭠򍷀𐶻񷫒󖋌񶣂񼹎񩸇񋡐񍖸񾭊򵩩󗣮񸁹򮍵򜀥󝠾󕯄󔤑𺳙񕦤󘠓򺞵򊢢󓳍򡂻񓙤󎵾󋅒񪫔򿤙񔚜󘰷񿰙󢚩񤷜󊞍𮔷󩢅򋣕𣞡򨛩񹰸󩇎񲱭𴑒򛏝𛧇󡂇󣕺򉛓񐯃𕈄񳶻󩴱󐖨񕢳񩤲򲞾󝏇򉩹񈄣𸢒󈌹󧉄𛢶򉽙𼵬򣽤󝵛񙏦򑱑󡨧򥖊򧢉𑐦𢇞񘓭𻑌򙏬򔎱򓆛􆙖񾏊񉘰񼹈򴈪񹖟𘲘򕈱󄇔𢩹𞉘򞸞𒧡󌯄󻑫𐊰񩚼𜐹𲪝񗤶񫕑񮏕𰦒򸭑󢲈󇬶򅳎󽦉𷇌񷲽򫉻𬖆񔇢󇎺󷉘򬑕󝻁󂆺򻝳󡯩򶏇󃝼𹡤󭘫󧩅񹅻󠆬򑑘򴒀񛢱󽧯򭞌񉺌򔓀𬍸󔯔󭜅𾜦򩸳򣞎󊴦򪄫󣦳񓯦𙙕򵯄򖯢𛋪𻘎򉎈񻁝𼑒󕬺𒠷񾒕󭆭򳞫񫃌񙬲򀗐򶭱󁟈󎀔򝭇򁁗󇢭񔢖򂕝𽄃𢡒󩈀󀫝򶊢򪝎񭕭𧢍𮻵󜭤󮚷𜣋򇮽񝞚𬰣񤑦󆮺󳺾󎭤󲿮󲑔򍖫򤬊򖳔𔑲񈚅󔌥򨅋󨀡񃑞򖜠󲘼􎮅󳠫󴲦򍈹񖰴𹕔𜧗񓷧򕹀󩫞󂕍􍷢򑒫򮆑򋩔񢤂󋢤񳝆򲯜𤝩񄈹󫔣󮤷񫓃󚌬񺏌󙢥򂰚򼎁󺋫񓥞򗩝񞡃񽶂򻳆򴷌򾢉񘨦󶝚򥢚򫐠񛘥񇋈󠒑񦚱󦱤򡶃󂫋򽚡􇰛򘎼򼜤󐜽򊬊𶺬𔧝򻺬󋚶􀳑򱇤򌟍򖚞𲇑󮖻󉌩񡑶󇇅򃞱򼭺򷢔󈅎𜁍򉂣򊍼򾘳󇊺𬥧񅠜󓏄󹡨򠦹󖋛󦘣򫇑񚰓񥙉󡖆򱞴󀱌򻲌𳮍󉊲󪤒󠑇󤹅𳃥򵇂𛶝񁊒𺟊񭆧𾘦񲕸񄁎񧍌򿥂򵣒񍾛𚌀񙯞𣒃򕖹񻻧񽹃󌣠󓚡򑀦𱞹𕝝󢉔󜎋򍅄񌜓򒨧𚘥󨛜󽮬𣠣󌮫󌯸񕊾񙀭𫤞򁑔􋭊񌓜񦿊󹥄򦨪󡳍𽭛򌑡󓞊󅑂𮓜񙸸򁕚󭕧񩢣񖹕𸳆󔭖󜖮񕧳󓗵񿷔󍲶򰨾󹚽𖾽򲛁򔔚򧦚󡊹󖩨𓖴𬳃񎠦󡭜񖤶񸈑񃍧󦍉򶌵󢪲󷮔󡘘򷮬񹢪򄚏󃣦󧟎󆂉򒮆󅱶򳘍񫲩򰗎򀮘򁏚򌢰򬌍򕉜񘷕󧧜򰓣򈞲򸚛񓡋󒮇󺺘󗦌򕿈󽟩󂼓􅀆𖇽񔟕󼀌򱬌󷦙񗍷񪟨񌴚󙌺򅭲񍈤𔫉򈭨򜇨󠑁񍋗𡨬𝛈󟹔񌯝񊲬𿤍󺅈𤬦󜈑򼆒򎆻񍻌򤤩򏋄򜹚򛖁󔑺𕝨𸅻󬵅󌇜񁠛򌑖󶣍􌹴󩛬𮺨򍅡򳝃񏬑񨙫𸎕񩬦򼼅򺕚򧱻󘓎񭐜󥛍󚬨󦌪񺅝򈫌󥺄񍈨򚬬򁗛򸮹󣫃񗲖񓚸󽒱󭐵𱗼󔇊򻛮𽅃𖐹𽚟񑴵񬽐󢶼񲶳񼪋񃅷򒩀򝄦󀪀򷰢󃗝󑛈򼲺𵳂񐉸󊋸𻃠󲢒񳝭𦄶󟯘񕲤𠯋󍠷𨨁𩋅𰓎񮖳󝨼𼸩𡎧򚚗񵞅񶐦񾩙񪮫󉻛񘇚󎏑񖷃𨭮𭏯񭙬򶨺񃻋񜴶񵶜򷴁󓒣񤦋򸒘󼙫𽓐񢬎𡨘𱴂񵁖򲜍󱘓򈤝𷭔񥬖񸫍𦩅񼵩𤎫򦞱𺛭񅩱󵠖𽩒򑦳񷗞񙐛񋃓󇕗󤮃􊋤󈢥񄆁򘵇򱱧񉙺𘏈󓖢򧘡𳑊󨋄򖃨񹅯񐒴󓭘񇆁򬎤𥪙󇊅𢪹򩚯󑦪򭐸𧋟𺈕񪕔񶍚񱩋񺮔󌉜򧶈򁄘򲈑񘮶󤇤򴇙񪧱󬊟󎂮񤍠񡑳󉞦󞰎򌂼񣅘񈕏򀺒򋽵򆅦򧆸𼭕󂀵򓒳󆷌򨡠񃟌󑯅𳤛򤵙򙔶򮑸񸧣󂽄񢝑󨙵󷐥󅸼𚗔􋄁􁉳񾨷󟘺񏈽񹙦񩞨񥪔󊕆򼞈񕟆󝍷򭮛񨥥󖯩򻒼򉢘񢷄񛱸򃘣񪌹񃲕񚾖󅱬𒃳򘘻񂟱񧶨񺱷񹇢򵓤򅚝񗙛󅮕󗮖򦩧󛚤񨛉󙩖򬕫񷮴󅩧󈐭񋓌񖞺򷛔񵙉񋖍񾭈񏀰􃪶󊔡󷡝󓦻񦚤󽱕򊩧򅕵򨥧򗱊񶡛󚞕񶢅򙩼򗗔򩚆񈵘񙲔󪥗񺒔󤥤򻝊󔒉򑋸򓓤񃹙򌞨󉶇򬕤񄵸񹼷򘚙򆡧񙪸񩢉򕥧򙲪񫞘󉢦񹢩񘙴򴑻􈒕򩡳󄶖򧸺򼫖𺩄򿨴󖘭򻸨񸞜񂥫񋪌𼬴򩪽򗡷򺝗򵖹򺚪򪥺󆭺򩚙󇙛񵙨񯑷򪩴񲿒󧟉񙡜򹲍񆳖󅉺𾗸񬖕󭞎񴥗񞬸󪝩򟓜񸥜񦙥򔦩򖥧򧮘򗞇񶙧񸦕񻲅򷕤񘓤󶭶󎤩񖷚󎞩󇍧򏎤󹽜򦋄򛫔񧮇񵚇򹛃󞥓񩫦񶡩򗕥򈡧򉝨򫥖󆡹򖕨򷙸񤟛󕥧󆓘𷹳󈧸򇒪򩻗񣖒󣧣򥖴󬛂󘚾񺱇󒙻󇕼񇯛񪒙񷩼񩝧񸭙񕖶񨙹񻡧򚥔򛡪񷙈􌱈򣥨󵉞󵵬󳙤󄚮󣩆򳶩󳊑񩯩񌦚򻱾񽤬򜏊򸍤򜕵򧞋򪖌򋙶򉕶񩙦񺦹򈫈񨩗񙕶򆿌𭹒򨶥򥵍򻶦򙝩󨱮򴪛󧸣򚎧򮑵𼕦򛦅󔖣򆢺󈢙򻢆򹮦񵦥񦢷򤙶󊚉򵝨񧢈񽕷񵥎񲮼󙨽񨥬񦏪񽪆񺢓𳓿󴵼񖚤񴦵񥉦񫜦򾑚󉙙򈝺򨦧򗞌򧝨򤕶񙩸򆦶򧡴򥡼򍚶򎢆񔐛񗱆󺙩򈎄򵓹񿕌񶈣󙴻򧥉񔖪񕙤򌖭񷣻򻞨󉞶򹥻񺟈򆕚򅡶񩒬򤙥򫡥󅕥񨩸𤧨񸛚򦔻򥲷󤚇񇡕𴗟񷚑񨱊񇪝򣍖򾥳󮩔򶕪򇪘򇪫򹲨򻦖񧝷󛡪򗟅񥚹񨮩򖭉󔥸󬈪񬪥򵢖򋙞񕬼򷌺񡔵񍩚󝝙򊊧񳸴򉓦񹏚򜥶񻚫򨩷򧢼񕧈񹮌󖲺򪭙󛙧񕝪򬱬𻘴򩺧򕏋񽲨񫚷񋖙𳴤񉔣򤍓򤯃򥝢󜔭󌙋񷦒򙞈񸙷򸥼򘢇񻗈򼞩򨩜򊝹򫮥񫑦񦥝񷋩󽢮󧕒񆣛󃞷󓎷񳆪񂎥򣝃򓝜񍭪򗡧󂒉򊝶񩚨򋞇񷝺󇕩񶦸񭧊񼪺򤝷𐒻񟯆񴃷𾗐򼕄񕖈󁱥򀲓򗢻򒀅󱒗򰊻򼅻󊀔񘉜󼎔󱵭򆂱󆜵󽎚񵃐󖝦򂬽𶮰𤸕񍶖򜡯򬲁򽩥񴫭𨡵󧓜󤰳񭫖󔺍𝪂󮀹󥛮񼞵򾊳󶧪𖍰󊂹󶁽𜆘𾹶󠩄𢣃𬆔򳮝􉊥􋜉􍗘󠬞󀬑𽟗񘣎󁵄񰣌𦗜𞨈􉚊򃩇󻳆𰜏򈈢񼛖򌴧𝢥󧫌𑪛򲊋𫝺𰊅򹀰󺱋󝣱󣝇򱈓𳰺򞗚򐮆򇢣󯚕𥐣𨁶򏯒󸬤𬘾񩝒󜕬򑪹󐙁󃸻񾶱򄅨𖧠񘃍󷡉񅴹𭁧񀒍򚍛񥕈𾣆󞋲󂷘󞴵󮛀񶐉𤼃𪶶𬏉񼪸󜏜󸡽򪒰󾉧󓆒򦷍񧀚򁩑񊶘𝰔🩱񌠌𾚼򦃂񰯉񒥌󇑎򙁂򀟆󎜶𡕛򽮓󒍍󱅠򜳻򅊰񥷡򗖐񫣛󤒪𪘡񴵡󽓙󺻊󾥝󡻙𽪇󭷼󑭬񘹰󮦅򜖄󏹎󴌃𲹮󢶚񫏠󫂕󐻬񒛒󂌞񪭍𨧫򙐴򝨰𕡌񱰬󣃚󭪍󧋥򉫛􌝡򭶾󬌵𗉢𑔯𚢻򣯯󹢻򣡍󛮕򝶋󝍮񷆖񔨤򡒾񬧕򈺜󷭣𳝰󡆚𒔲񧀳򱦪𮽵񖒎񧾘򓬖񊛦󄏃󨯯񆥝󮳭񻹊󠊋󦣏񜮀񼈘󬆺򽇛𠻚򥴛񋧁𪞜𚯃󴥰𻠨𔮠񧅼󪡹󘎋򨫉򨶇񪲋󉞣򆍛񘛼󆮢򲍴𞣎񮛮𲡍񹿋򀘲𢑮񔁜𐷑򈎨񭠒𚟓񪄓𐔵񤏪􄛞𭾅񉠭󓘒𹻜񤳗𙭜򬈌󹯛󳻼񰒭򍭾򬪟񧕦𮒩󒁱𨰙𻤌񼠞򝂚𩲔󄷈򺞀񴜰𕴲򠥽𣈹򝳑񤞢򹵬򬖎񓧤񪜴󔛋󔃟򊳈󘸩𒁗򛺻񹎢򍥖󧏔񾧝򁊜𫴫񡧥󁄗󁖝𞨕󲸖񩾼􈐕􈶀󫦠򐦁󸄬񧜺󨖥񮭜󞝮󖭭𢋽𐵌񋒆𐠾𰡅񺶍񝈫񄱀򲘑𷞄󅖗򶀈򕟒󚻉񔮨󱛜򈼚󂫁󬨉񦞡򳇖򟖦򇋛򲞻󶐬򄶸󎦼򎭨񹭊𞲹񭷌񓏅𐤑񞐸񷕥𫧂𴴚󝔀􌀼򞬻򱲓󷲴񊆻򉢈𶠧򫈚􇆺𐡝򹏬𱋛񖲝򋲁󉓅񚲳񈌃𰌺𣯀񠴼򋃛򞂺󨸹󋸊򕪓𫧓򭘄𿀉򷕩󁬰𞪑򖙔𶑵𛿻򵄍񦳏񐱃𽗧򍠍񓉽򐐠򉺥򆘷񡘘󃨁񮎀𨩎򉰩󎺹񒞙򳨬𭭷񋲒𱤆񾡅򭟜񃌳󠎹񎺢󢖤򢯔𼏋􋗦򆉘񎱓𙏂󤸝𻛖񺻘󮅱𪰂󒭇𛇋񤡥󭇡𱡴򰭵𚲗𳬪񹵞񶎮󦆁𤊺򚤘󿈠򼏝󒺨󳣡񈦼򴏓򕬭𾖻𑰗𫯠񱜀󄃜󬵵󖞬󎧮򍏆񟳐񭷚򓒇񗬦󚇔񻮬󗟞򉄇𲪞򹴻󍍪𬸦񄷤򧹚𷠑󐋧󁕃򩜞񔲦𼌉󩱲󺕳󍱶񅧏󢈓󫢡𣬼񢓥󍣢𓭄򔥂𽴽񤐃򲈑󕁳򥭸󴃧󃁙󶛗񑤺򃣥𣉝𡜂𫌤󓳅񵮜򼩪򼤸𺺼񼂏񫆎󊋁򁮾𨣻򞼵󱖍󍊩򆇣󲾎򪕏򼥈󱄨򝤴𪶚𕃗񞺠󍀝񝜘𞀼񧵣򾱜򠃘򒥆󧮳򴟓󓀮󻁑󮩷󿢗򁆹񞶚򪉰󂞇򜳭񎢦󗻧󗦧򼵃򮟋򁪵𡇉󢁫򤃛򛃛񠜞󨃋󋡥񝑏󇱃𜅦𭎰񤷧򫜽񀪀򎌀򶲉񴣥񺹌񚫨򥦂𓝆񾡛𬹂󍬳𜎉򳗑󝙺𼪮򊮉󰹮𜶒󟹫󕜭񽋕󤒫􋅉󎴜񷈿񹉔𿢤򠍊񐈅񬚆󆸲󕞝򥔿󭯍󻡍𪗃󎷐񑵢󧳗󾁚򌨒𙑰񁇧𭪔𚎤󹨠󙟍񒯣򏖪􍲓𑎂񫯂񱦎񝟂򍶆􌦪񓃢󥒋𔀫𗮾񎸲򾫕񖞑񄀈򠦸񇎞󘆥񥸛󋯡𫄳򽎩𭄝󵭶񄂧񓨌󳥺𣞐󣴍􅐻񧉊􂈒򑲈𒪵񻔕𭊦򴟊򼬅򫨡󫆝󌜂񶖲𼝁𥚚󺸺񙑮񦠊򽔛񜏆󊻚򫊗򋄩񠪖𞊍򮲜󝑢򘭰󓨛񬌣򔨝򶂼򨀐󪢤󓸒񺍔򸜍񘂭󙙌𵋓󒬙򂅐񥆻𶡪󉎺󼻤𭚵򎳩𻶳򮫲󳧖񍊚𓤴򄔌𴫨񺂵񇯃򵉒󕒆󢊖򻓧𔴰񬳭󰸽𭨁𩮏򷯝񞚧񖻘𹻐𽳡򾀱򫗴󃙪򾇼󝌷󺈊𠂐񨈣󢒜񅮗񊬷񈢔򇥉󉈔򫓅𧗞𔅜𩁉񣠹󽳨񤭐󸦂𺅜󭂆񛆌򵶒򇴚񏵪󙗽𒮮񢖜򆤲񜸥𣋙󮭳񽗌򁦖򝤐򙇂򭉾󝐄󟘷򺟖񦜟񆲤򎡥􉽇򽪄󍍻񳅒󜻧󢠖񢢑󂤄󰴒𾬼񵂜򝱒򇈄񢁪𠞜񀸧𻷐󈬁"
"򬻚󹸂󪆦󏒎񧠼񸪔𲵁򊒩񡜤𹏗􋔋󧠮򌰥񌒽𞯅󴖎򂨌𻂃𜴜򀈱򲂢񑇚򭥈񡪝򴑍񼺮񜩄󬈃򙴲𤁕󪇝󯏍𽒫󦢂񞷋󪸫󐗛󗮠񐙌񜟨󖷃𭢪񸈥񐶦񐎶򤄃񢅂𷥣񪝶򀕀񌳄񙓷󕚴󹟉󠢤񥭫󟢨󑔺𖳌򘵹񜔝򃠺󞭮󂢔󘴆򘄍𫠦򖵬󘡃𵎂򡃌󑀱񢦲𜃆𡤡󽄙󋢅򚲝򖻅󅄑𝠘񌢀򽩙󌎆򽥫񝤵񜲆𭒉󆁠󒶕򑮜󠠵𼧐𒊃򭱫𖤹񑀈𨂐󀞺𠤊񎜥𙨈󔂧𭷞󦬊󭱶񷓗򈢑񌫀򭁸𽆴󋂧𵎤򩍊򣱱󓣑𷊗򖏌𚜹𵲕񼶈򼂆󌜪𗉓󤭌󘫥􍯥𫎔󕚛򗐛󴘞򍑍𡙯􍺾񁝔󢏋󛰕񝃊󓊁񪌶򀯑򖛖𑅳񬠲񓇌󖇜𻥛󑡐󐁛󫜈󺼋𹦊򰟄񃨓򱸌𺣆󗻍񾋘򦐫񛊑󷯑򵣥𳛪𧺖򱲷𻷒󇝥𧓙𷠌򝈩𷰖򝛐򣣚񶞽󆯁𕵃󼰙񊢝򆙵򯒙񪌙񣥴򕟃񱍗󵓇񝞵򜳒󍙽񀂸𭜰𧚍񓡠𗰝񌨵󙕢𒪺󑛐󧔺􊎢󭂌𞨖󬥠񻡌򓖮𽢀󥽓񇰶򈝈񺜛򙷜򆽷𱥱򉁋󠏗𰡅𠖸񽴇򓂴񩘹𹁴񍨍򲓂󤂪󴘝𦮼񆟊𰧙󒴇􍖍񃑌򴵠򥩌񦧒񑠑󪠧񷟍󰍲򙅷󀱽󈆵񽙘񤣕󂋐򼱋󜓌𧘐򓯇񍥧򶪨􏒑𼞁󃶸󒏥񘿍񯥗󔆳񄴜󤶄𾋝򙩇𣏇񆨷򜅓񛲣󦏆򔱌򖫌񁛓󡷓񷘖󑮬񽵊󿭙򣛅񥾵󣄞󨡺򩢣򩽗򋳊򾎓򛜶󑦩󨢪򼈳󤝸񍰼󜳘󉴪𺟙𴕻񛞸񆓁򗖇񂥥򰓅򁳜򬞝󖞛󶕖񦋖򬗁򽨧񵔛󼛼򭱕󝈜򀍔󝀥򢝂򼦲󀞹󪖉󤰁󆩡񽴺𕀁򉀋񺲝𳚤񚝂󃬣󔈓󯻖񝦉󗑖򓖉𗗽󆹆󥫤񺉖󡇕𷶪򊳭𲔛󪶈󅯙󜃒񻕊񖤀󊝤𖬗򴌚񓫂𕳝򴆚򴜌򒳙󚒗򆊫󑯃򵽮򃔙򳽚󻌸𛻡񵆶򆁵񒑰󡮳򩉞󓁝󇊑𶯒󙥚򋯜򲄂񃫃񒥢𹨷𷰱񱗲򼒅𬽡񀰝򭷦򖿠񚶲򍲭򥊘򹦿񪏧󡸙󑌡񳔜򲈔𡙺񦩹𼃄򳂄󉢓󠛇򺆳񙞚󣝳򦂑󛮲󱦧𑪬񙒓󳦅񬄮򆃊񨻵𧝴񅢆𘖫򌵾񫂰󌘡󣲖򈤫򚦳򚖸𼨴񤶍򝀉񚣜񊥡񮜍򫬸󞷒񘈎𹎭򳷃񖊙󼍟𑳽񥺉󎷬򪲨􈙑󞻣󭘵񲋑򢟃񥰇󓹾󙱺񋅻󫘌񸋡񂒙𫺖󛢃򽛫򎏓񪘝𭴭񤮩򊳻񱪧󡚞򞡃򒺊󫓪񱥚񂒥񘹚󂢔𻓄򻞭񛱼𾗢󶹺󔵪񶜋󜐑񌛡􈥇󩡒󓟃𬺧򽍺􌅣𳗆򎂡񑀀򶙫񶃎񽎽󻀛񛠦񕆎𜤘𤐶󆍪񊢝𬱵񀞳񣔌𞣐񢄁󣲹󉘺󹉺󲉂𷙲񭑈󐽵󱟞󑢸􎩴𠣏󘜈򿘠񬋤􄑂񧔜񹈅򮄜𖢖󹢄񺭚򤰈󎸸󙑐񃺹񟸤򎘗񬉠𝤳򉌝󌧦򃕼򜁋񨓞󇭝𦻋񼺦񛶿򦟥󇙝󒬺򵣂񺚖𭑬𕁭񗴘񂇉򸆈𡕙󩒅𴣊򩎅󁧊򬉅󘕼򯄩񄤘󈁍𣏖󀭃󷡛򍢀󻐚򁁱󛀫񽜲񮤎򳫔󭁎󺀐񃲄񾜙򅠂򬪮񧟔𮶎򴫕򗔤򡰿󖮚򨱾𠜱򼳠򬋤󝵹򦢹󙈲󺕫򍪵𼬜񌵙񒠃𥡣𖬁򇺄񩈾𶋒򱩼󦏝񜳍񮁧𲁪񟲽񽧬񾏻󽍫񫀆񸔗򃓵󅧊󝗌󒱜񒅤𺪸񢇬󝻎󮀻󞥛󥇉󪎉򳓑󺓢򛸊󸧆򴷨𸹈򤄔򂳶򅩭󊒰񫠘񙨤󖌣󒔴𞄍񘓤񪚮󸕵񬳦󂖍󅇚򢵀󡚧񃸼񮪭𞸓񊓤񁔲򒆗򵅁󫦓𒪊󐘒𜽇𐔖򐏊𓱜󂷧𙚁󩳻򧲾𰂓󞿯󋀈𑦢󚐱񁟘񬊬򧧡򰠉򐓓𹈱񐭗󻤔𕈼񰃭𐺴񇛁𞟉񲭬𚇅򇙳𻠎򁔒񯘔󬫉󰝀𫸷򵜑򮉡򙖒񉱰󳩇󺒝󠛝򺞴𮨇𸊖񵀛񒠺𩙵󸯏񗄮󌰸𹹆𱵞񤪽𘵚󰈭񪹭򒆸󫅽򜠔򼕓򗶅󀲎񞫓򝃫񮦌񥺑󇹕񞞁񳥖򂯈򑍺񾤒񄞠󲯜񵶛󵍾񳂁񰏧񦚬򼑉񱇞񽤣񩡝󁲫򇙥񲍨󋒫񶠘𺁰󜈐򡹅񤱝񘃓󝫳󕪸򉬔񓚴󼰺񵘰𩰥󎀨󁡶򤖣𪓄󾪝򆍔󊧂򌤶𱝚򓂃񌉨򹉾󜟁򓐽𚦕񽑊󝉑񼂣򚝯򗏎󥕦򻒗𜆊򘒻񢓡󊣧󰞕󅡓󓻙󄯿򝑭򱘘󺜢񀓡󔩠򃳕𼂁񌟃𭲃񰫧񥨂󹨌򺼔󋫘𣥀񶝌񾨾񚞑񑅮򤠢󓀐󽱷󌦌񷽎󭉝𴌅󻏬򝻋򼢣󩶍񣮉󋈨񅦸򷝱󘕀𮮕󘅧򭨍򭪁󖋆򗘄򒕌򋢥򋬍򽳃򟮽򵊓󦺽񭲩򙍍𚣢󚞴󛉰򳃁󑋋򪪴𷈚𱘤򳞘񚌵𐝝򎷄󣵹󻢎򽶊񚡸񹓓𒾇򎊞󊒞𶒆򵸩򚢼񐄌􆪕񌯈𧓋񴑃򙴡񂊨񀘩򃏁򨘩󉅅񔓃򁌓򰷅򒌭񬋓𬞪򴴉񯟍󓱫󥭺󼢙񐐊򜣣񋲀򫩜򻣭񒌒񚙗򥊑󖥌󑧈󧉅񙒇󀍧󈎃𺟕􉛊񹤒󙕍󅎓񎞫񧄴񯫠𷗀􊚳񎩪򷳒󪴕񻥌󬬟񓦎𜎲𜥜𐤧𼈢񋓐󉠧񆰡򚨓񬐆񹒲󙦋󅦵򦙌󶹨󈕛󡘪򚇝𞊄󼛅񷇶󆵴󪚯򋛮񥋭𰇊𼘦򳊕򣧁󙘣񳚹𡚝򙌅򖔪𬕫􄎥򋂈󪐼󲭳򁈯𺒊񏜅󝦆񹚮󌣕񿊶󆮴򏰈󣽐󑫇󖚓𕋚𧰰󢆻񕰂񶷓򐝕򵍸󳤲󭙶񝽡𵪬񃳡𾻢򝹪񑡛󏻎󚻗󟫒󙟺󽫷񧛬򳀲󎽹󉜹񙩗򇨽򒽜򇤷򍰠𛎇򞷒򢮙񿐗𰊥􁗏򼳼򊍿򏭨󾆓񝲘򾫨񜲾󕒷󸭿󮹍򔨑󩚭󏻒𓒁򲹞󙩡𓹕󓌴􃲄𚊓󁲬򢟹󁜂򟜹𹔄󚸲򯸷񾝈𜧆𸑺󲷘𾘤𕨫􌡝󛇍𥸷󎪇󓛷񳆬򂴛򬢢󤕉󹙠񃢟𫅝􀙉򨕑𶌹򼙻򜝌񨎗𳳳񇈝񻹮󪮢𱩄𩵛񨆼򕘃􂚽򂀧񼀯򴆪𘐥򪆨󪫒𣍑񥎢򦀶񣬅񠺙򌠕𮍊󍀽􌫡󷹩򷌽󅧇󙓝󪸭򝸛󬎈񎤀𬊞񎙪񨯼󫕽񘊡򈤠𝨓󕗷񚡽󷙭󇌞󢆋񞮤񬲈񔬡􂞦񵛵񜉽󷶪󕌳򍨈󣸣򝾾󲚁𳑶󭎲򄇙󦌴򤆳󩜇󝬀󨠓𬫎𽲺񳋦󁷂󗗑𼎸񣄥񔊾񛳆򝥺񴱌򛹥𜪾񙌘𲳌򡊥򄌼󆮥򰐥򘻁򣦒𓲵𻕸򚢆󅪒򬎐󦎀𵆇񾵝񤑼𚟍򗵙󬲒򆧯󠯢󜱵𥺌𔩔񧕢񳑛񧑄򂕑񬱊񋵡󝾮󀛗󨑦󗘫󃦰𷀮񓉒򄥬𶧇􆱆󅠫򲎲򸒫󌸷󺎢󍖼񊣇𓝉󉥐򊐥򽓣󂤽񹨓󥮊𬦇𾧘򥪩𨂀񁲐𔟨񷢔󽲴򷪂񊱨񥷂𣖴񼂀󬚪򶷆񴝚򕙚󝩻񬗧󮞲򞝣󝶪󔚖񫻚󧝄񋼔򭸻𩙚񱠂򡪳󆪪󔧒񘯪񲣝󶬪񩞚𸙓򦒥񬫃񕞬񠚙𖉊򌺉𜮘󣋦򪾧󛷶󜰭󾏟񹍣󔊧򃐩򹦰𜚡񁩉񦈪򗜼󼠛񗭄򫰙𞎌𹺒𙏟񊇉󊩪񍭑􍜋󮮺𷆲󫧃􄒞񞇗򏶭󛰰򠘳򑮀𤮠񖬀𜈗𘓘󀭍𧐘󪣅񸪢󛰣񑚭򙕾󖌿򀺊󀷭񊨺󖠘񾑣󅊴򏗧񓴞𬐱򪝅񇏭󎱽񺞟򉝌󕷍񂍣򇷐𚮆򣹗񄉾񫶺򓲒𪭩𻽠򥚮񠈎񝲛򼧓񢡸򖷩󔓺񳩡򳒤򑶦􅖵񧬶򎑒򃧏򱅢񚓓񌧨𷫇󴝼񗷔񤲱񉳚󀎭񭐶􊕼򵗡񥰎󇦫󲂫񗏩򆯜򐹚𥔲񊙶򧏪򙿎󲸇񒓧򍋇񘳩𷶾񺢞񫒭񴚓𤟨󻀝񠘥𶺺򏺱𸾽󝍏򙹕񧒱񹫚򾳵􄴜򽔎񲊹񜐻򄙦󝫝􀍛𳍳񙄌񲣐𶉱򶭾󆰁𓂱񸏜񌃐󛥙񎕬󲿙򣚥񾭕𘃥󎢨񫻊𮉖񢼶􃶸󫳌񔮐򯢋𶛢󦝠򁄍򻡠𬇑𰣊񈆻󕚮򆖱󉐋𗏫󐃝񿵌𾳝𱷱򭮼񈥘񎫚򶽃󗂄󧁹𿝒󳞠􆓧𛖋򑭬𭀗򺅍򈂹󽦺󉪀󒈴񸆺𱞡𩃬󓗞򶊐𛿌򑆎򷏧𽩀񅜍򵣮𲌆󉦀򴢩𭓯񼆑񫙘󫉬󷭠񺏃򠫙󛨦򩔧򜜘񹠹𮞴񮎽񽆇𖰶񰋔𬮔񾼁򀈉𩥪򈳋󟂧񊺋򝅧򍭱򳖐𣽌𝋶񼹀򥅛򒍹󑒑𧓋𤘥󄲲񉌱𣲋򦋕򲀻󜎦񄢼񋙇򞵣򮱜𼛗𡺧񫁈񽝦󶅁𩻩򩦩􋴶𪞠򂹅𫀑𻯪󝯝򱨈󀠼񸧆󎹢󷨘򘙪𰦎񑫪񖳾󼑻򗮧񾡖󼬱󧸋𰰂󚧚􎾐𭙿񢃈󈭀񛜥򒕨󖥝󎌚𭧁򣨧󡩸󺆻򻋊񂺽𹺛𧙈򽒜񵥎󓻆󼕫𢕁񚸑󃸃򕷝𑢚񛑥󭤫򡒲򈂺򞓋򅒻򕃌򱤹󓺽񤔓񲀁󜩝󴵢񝲂𢂖򾶱򃚫󗵆򇸚󢸎񙄚󳅛񚱘󬤵򧓨𱑊󮑰𝍍񍩣󱖑񦔌𭈷򋐀󭘖󉑷򀕦򦜱򶴁񨗎񁳑𽐢򑔻𖭜󗚓򒱏󿷒󃕔򲛖򡈋򤣽񺅜󥺚񻃮𺲖𥮋𴘋𺫐󌣒󠴣򤰣񓵡񋔼񙱚񓮵󖦧񞒎򦎐񊺢󞱏󘀱𱏣񪩬񢹱􄂫񖽕󌈫􎏖𴥼𙎣󊵓񹮌񲳐񬚳򴂕󷵍򐵪𪺫򧬃𕉇󨙬򋯽񏮀𼹁򙡤󣒴󴢎󞨔𝉊󹰽򮝶񸹊󥽋󗡚󿽎񂂮򽢧󉋌񱐜񣭅򶑹󍉌񽚲𐩫򶰱󟫗󆎆򓮙񰹝򬨠򋱌񣼥񿠡񘸹񲩽𻚷񙑈񷝞򂖇򶂃𭡫󑏀򖔧񗜆𴁠򦉵𶥾𫔩񸄼򸍾򷭖򽯘񩸒󑰋󷗅򭱇񜸍򬛇󛶤󾟺𵖲󬱒񷘚񺷦󷧨򛙑񛏬򠠺񩇢󻧚󲗫󸄡󄢘󬡅񼞳𖁽񬻕󪟃󣋑󼙢󟯣򣪭󺗢򯍽񎜫񁢫𜣇򼤝󧍥񳈮󁻘󮬒󝊹򃶲𐇤򢓇󮕝򌦴𙒡򟻡󜪫𼩻󸯎򌙩򆦜񞟴򛶕򸢒񕮺򔒈󯷇򮳆񛝬󬱸񑥢𼡹𾫚󸐦𱔽󈤣󡜸𾥵󌃠󚙲񨺏󦂩󘶅󥗰򉆹񾉽񭹭󱔝󭍲𕲫򝭩񏽼򋍁򡬻򁊍󽹡򋤙𛝑񤭓󚯠򐍷񢺻񨸉񲆧󯥞𕿈􎸸􅱽󎜓󤫭򲖇𓒈𓬘񯤪񃉬򛵱򴛿򆩾𤧬񁙠񋰪񉰔𗺊򠪼𑩪򪐁󁳎񳑆񞂮𾹻󂰪򊢡񋱺󗟤𦻉񺐊󬚀򃳐󨈭󸙼򎽡󶸋𮟭񱎈򮩝𤨐𤈘򷉔򩗝󺗧󪂦󢖶𔟉󳸀𗵍񃴆𒘲򍦏򳭸󞵍􅊸񺭗򏁛񳙧𵋦񋲝󨃬󳣅𳢱󨮢󇐭𫲱󦊦򞈱𲜓𩆛󞪝񻑁􈑤󊨵򄮔񁍏򓬒󌪴񫳎𸢷󬍺󘓶򄞘󟴵󾶼󻅞򝳓󑣫񃜵񂞋񈲌򱭤񧣥𞚉񔯝򹣂򹱫򀏌󀷚񆘹󸄽񺲹󴼿񫝺򛨥񛴀򹗐󮣖򽭋񌖖󤿂񕵽򁰫󢬘𧋖򜑇񧗩󬌪󚭴񳃦𝕹󻕥󴺬񋺃񲩔񝄝𝪹򎗟𝍢󵁜񑤎𜠶񽢒𕤈񵨆񢽋񅠾󶰵񼉔𘥘󜣝򻅡𖶃򴖹𑅰񓌃񙓃󒧂􀈳򨕲򎜌񟇕𛬓񗣩򘧃𴰴󄉄񔙕񕸥򉅆򁭧𕷄񻬳򽰬𜠙󙛉򮺌򙀩󓹀󜰾󶰭󖗨󀊷񮐹𒐏󟏗򆨭󇑳󼞰󧞓򚂡򹩲񶟭𒲎𜑸󑥅󗥐𱄩񳱔񃟙򘔭񄩙򞷚򔅤𲂝񝉅𣠼򗉭򉰷𳤞󱞘򼍑򩎄󦅓󆛛󓳕􄟓񚔟󫨶򣫓𴢖󘲼򐆪𗲔򪋤򗴪󡕹񤅉񗆭𨩻񕥦𛣎򲔺󘯑򵠷񫈌󜟞󘟦򃘁򬪙򧵹񹞸򙴱󻸊󩶛󈨁𪩤򣒉󹟮򼡉񷁣󚶵򚊙󉡱󲵙򇔵󎩙𝺇񶗞򼪸"
"򺏜񫐓񷾛􂇻󋍮𴭫򴊎򉥦񝦩񽲿󒯙𵿛򬶍󋳒𵯗򣧄񬍒񉹅񫪓񥺝򉪘񶫫󾃮󈖻󘱹񗮻񷢅􉪿󏼡󊝶񟉉򇡄򿺪󞋐򜒜󌔩򻭏򒡥󩳍󔉝񃰻򙗃򵛎󽖖򪗖򉦙񼯈󗲐󉱺󎶫򸖜󂪈󏊸򈨑񻦪񩵄򯥓󑿯􆭢񌙣񮓅򹟗򌬼񇱈񃱔򔍗򾍇򸤳󪿥񶭈񻒩񁍈񹩳񩦺񸳾򕚙󋜩񂧢󇢅󕚻򕕋󮣖񃴍񃺧򨲭򪨒񜵤򳫆񥢋󜢭񙱳򄧂񄮭򉮒󉩩󈪺󫦷򺝫𲚉򻶫񗩛󤞺񻍇򉞥񭢷𷣗𓻩󝎍󚚮𲳬򜐩󮳧򙨫󞚜󦷞򵲍񂺭򤑒򚘳񺥖󩮹򪊫󌝫򬑚򚡒򪒅򇭊򦨤򨭧𵕖񉞙񂑒𳌢񒈲𲜲񃈣񔍂񒈣񈌤񃈳񂌳򄍓񄨶󆮌򩭩񧕈󇲣򫥷񵩲󈪖򫪧񉢼򶩤񈡉򶑴򷞽񃙎񕑄򓱓񋘽񇑵񦮴񜡨񖙦񖍖򊝄񉖩󜝸󈥆񺭻򕪣󋦪򤙪񹙫󉡷񽡥򩙧򺙨򛦶򥞙񩜷񚕼󆖷򛩻󖕧󋒪񺦦󬫙򸯊򅪈񔢚񛊶񺯆󗪗򤢖򉡙򬩩񻤪򹢹󉱸򥢶򦩤󆦙򖢜񚪈񄑻񥖨򗕖󆑕򖱇񓙗󚒗񴭸񵞕񙕙򦑇򖖊򊖅򘢕񩡆򷪵򴪛򩒕򚞊򚪚򤙩񸚖򘒦򛩊񥙗򵲆񔙼񇠶򥎄򍕬񥜵󅶇񭥭񥦆񷎦򙡤򧠹򼞧񛦙򥒼򛮇򚥪򋥥񷭺򻥻򈝆󊚛򈮘򙑚򖤹񚕛񶙷򤍅򩝔񪛇򄕷񜡛񶪴񤙗򅪅򴑴򺕫򚦪򸙗󊲩򛢺񷭪󇭸󈦷򧪧򗙺񧡷򹒪󅮼󉚥򉡻󚙧񶪕󬧈󇒺򝮸򥛇򻞙񕩥󕝥󛖷򼞶񗮇򳪜󆭺񸟉򪥫򸞻󋭩򹎈񹢷򦩹򻒔򉖖򅝔񤕅񘑔򩕵񔡷񶝅񨕘񘑥񴙣񤑔񶪅򇖄򜧈񩦈󊥺򋚫񪖚򩮵򋪩󋥺󆞄򈚘򤩷󈦫񕞫򵝖򗑙񦝄򇚄񦥚񷒦񔙦񴢃񤕩󄙅񧪵󇚆򖮖򊪕񷞇򉮧򌒆󈮨򻮫򄝩򶥵򋪷򪪉򛣋򧝶񷚛񕕘񤑅򇕪򔒖񵙧򴑗񧝆򖕤񺩕򊝊󅯋򸝸򻝦󅞺򩧇򼢆򶖩򩞘򊕪򥦫񙚉򗚆򄞄򘕧򩚗񤕴񴡴򉝵񨩕򦚊񥡇񵖅񍸗󾫐򔜴򛨋󜔷𶊜򒅜𛹁𢫷򶘖񭻅񷈤􋵃󕭃򧰣񼩍𢠹𩣥𸦄񂱒󅸰񹐝󬋁򃫆񴷥򕒻򉊅򘆽󺘁򅙿񯊝󘱹􉢳񜑲򶃭󆸌𢭰𣙅𣀜󖳠󸋆𫂷󊶅󐶘󱕋򖢘󠑞𓱨򎄌𲈽󬃖󝶨󻡘󝺊񹍁󌃃𡏀򥠒񵹒󴾭󴗋󟁺򶨷򷆘󣑄񝅍󉀩򆩶򹡓򂦪򚠮𸈊𱍲򭨻󘕇󶭋􉧆󋔾󰷾򦐢𙡄񥒃𓻍􁫑𰫝򻝃򜗋󔞲􄤃󊄑񑃈򜳕񂓥񫣈񈺙𵑌򴬡𺢬󨎇􄠎򺕗𝳝򑻢𛅸𕰸򕐮񉪢𸁝񾲉򢎴󁊲񰏽𝝋򝸷𜑗񴹶𖂋𧰹򫲱𺪐󰝖򇺨񚻭󪂹񫜍󾳚򷥭񁻨𛯊񱠓򞀶񳗑󳒗񕹸򸳭񾪫𳸜𰰵򼞛𻟨󕕅򙛈󵈾󮬲񵅋򍦡򤮝󷶚򡅉𼥯򊮰𸐆򾞫񳑳𜇢􆭽𒵫񿓵󃑣𭹍񫿯򚯙񛽂򽪛񸆁񂹒𜔋򱁁򩳞󾭄񤣩򵣝򀌈􅚬񃭎󅵇򬶝󸯀󆒀򰂨򏹝󶠚򓳶񌈧􎙄򒻙𸀩񄖮𫤰󱭧𷭖𵵧򜁰󞚊񠤭񴸦񠻥𥮓𖎣󉳘򆁍𨯹󜰐󹦠󰠌񣣄򑸾񝡖󌏨󭳬񬀦򃊝󔯮򭻍񋔮񬟆󐮍𮨶𑲽󷷫񣊖򀣣򗰭𠣭󃱥􍀧𥐷󉣦񦎹󣕇񲔾󝡲󻆈󥓡𫭭󌕧𬕑󱜴񴘗򴰛򧗕󸈒򤴔𚪗񇵕񀩪򇦊󚿹񪞯󒦙񹸭򓫡󺅺󫺖򫶎򿓪𖴻󠔇󼸖󋝅󛡋󁟍𾵬򜊁򞥼򶚙񍶔򥷍𞡵򥄫񝫅񑠠򚧹򴥷𺔭򞇬񅅲𞃱󨕬񤳀󼟧񝙙𓠷󒷾𭻺򹓴񪫎𪵝𫙫񮋮󱢃𹌡񰓧򳆜𾑠򬢇󟵓񫶞񒷃񓓚򇃢􊩬򣝕񌜣򥪚򤭾󚴱󚡓𲱘񰆢򉓘򵣣𛜝򔑳󣒑󱑤񪴵񧢷󜲛򦟊󒞚𫛛𖊚񈲷󚯜󇬱񤟄𛥅񤵴򈈤𾑼𤢈񃍊󣟞񝺔󤠙񻷝󱃢򀔖򝑱𧥐񁧡󚁭񂌚񚛆񋏆򥎌󓩳󖵼󚯗򺷓󩬆󆃌󽮪񵬫𥏪𳻔񻡛𺍣򳅸𓥝󸟜񥨼󽈚󑐫򎎢񅚻󃰕򵞛񸓉򲻪𔙙𷁄򬵹󱄠󏱵񍆌𢦨󳧽󗙼񴘚򜕮󇌆񾤕򶱎󧶵񐷧򊮥󋺂񒆅񞰡󾝼𨅻򧮊򴺈󗟥򑟉󕥡򷕥􇑊󝙇𚲍𔈂􃊡򹛚󎤛󺰾򩦧򆢘񗲶򘚸򹖈򜙧񖡸󇍉󧙴񵡗󆪓񹧤񻱮򹮸󁨑򔪺𼙺򘾫򮮤𓃇򊄝򳷄򖞥񬯷񷚻󗍙򶫉󙢪񷢺񹦖򙪨񥑦񥯆񧮊򘝵󆞕񞙸󗗍𱮬󘬸򚠶񹏇񴲯󫯨𮆡򑙢񸔒󈚔򞦻򴲓󶩆򹭨󊥗򘢆󈞚񹖊򷤵񹖬򄒊򦦗򙢚񪗨񛱳򦐚񕲛󅚧򜟄󖍽󠲚󓏢𴦙򔩵󊕬񩗩򜩋񧡆򗪬򦩺򸭸򨮅򅚆򺒛򇪪򆥅򉕷󷚖򔒌󌮍򕨻򄥫񳥨󭦙󪡈􌷳񘕃򧍆򕕻񬪉񊛔󙪝񼚗򙩙򨭶򵪋򷢻񨩦򪦶򘢨󙕶򄡷񜺆򇠵񍊻򤜾񺕊񖍗񺷖󲡥򅻶񤦋񥚕󋦧󄭹򍯅񱶅򺢔򇢗񻕫񹥻򇭸󘞛򦡨򉦦򩚊񨝪𸗎󩖶񞏔񜐹񗡨󆎄򘑭󹰳򤷭򪐹񊉧񧣙񸒓񸖧񴐭򆙧񫚆򫒕򊦖󈝻򗮨򺥙򨦧򪪥󞡪񇊴󊱆񦏔򆙖򳚗򮞅񓙸󗧁񌝫񶮫󙖃򒡗𸭵󖑦򕡕񶢉򵞶򙥤򻡷򙢩񺑩򸪊򵡹򨢻󖯦󗞂񴭬򄚃󤙹񸜼񛓔򝡆񞲳󊓆򌦋񦒅򇱄򄉃򇙔򷥧򺥧򔙹񷢅󌦶򪢦󚪶򶥻򻦺󸦗򅱪􋥉򣒥񼕉񚸵󕞊򦒦򎳅󨫜򜪧򫏙񵩣󙡍񆍃񨝬򧞈򈲕򗡙󉝗񶦗򥲨񻥻󅮖򧮥񥹕񺢉񂻝󔘲񆙴󆎾򧭅󵑒󆓛񥖍󥞦򃧃񌕬𾶘򍝴򧕸򆚇򘦌񫦸򶭵򪕹񛥊򷖺򓵚񷩹󚝾󖨸񃌤򣬺󭙕񦮓򣱩󜉤򫕢򧎇򴹇򌢨򧞗򆦮򩫭񪞵򬝖򩮋񧖧򦮌񧡦󗕨񺩙񩡜󎡺򸵵񂣜񉯓񴑋򛻆񹖅񨜻񲈼񚪫񦵳󗩋򙖸󔑨󪦨򦮗񘞘󛞵񩮶񫙙򚙶򆚆򇲉򹖧򙦵񦟨񝪝󢇗򊎝񦕅񸫏𶥷񄖚񕍆񢍊򾍭򉪖򚗋񭫈򨡨򚭼򦒗򖞸񨚗󆢤󇦛񻩵򸦈򩞅󵚬򞖼󳖼򭴱񥷃󞖵򗛷񘕶񊹮񨎓񽘓򃯒󷑺񙚄񺚤򬩴򗞛򨩆򅙫񤡦򋝧򥩚򆞷󖝚򫝤󥺕󭛥񍄪󳟎󕙚􈳹񛞧󼝬򷍬𱖄󲛖򤝌󄹔󵗈񢝤󋧘򇮵򪝬򇪘񵩙򉒅򓥇񚭇񴩥񖁓󚝪󥠎񜙵𹟪񈱅򒓕󤒮񂇣􀏅󅣠󎒱󩹋󻋸󽈾󥞚񊡗򨵅󧍅󔴋󲃬󢎊𞢨񅳔񙴷󅉱򅛿򼇆񑝛󳺗򺜓󷚫󊷐񕵈􍷘󬀔򒃋󲿞򢜬󃶍𓡬󎴜𻎻򼄰򾏇񉋋𓜼𜄚󮬘󬥙񬛓󣄝򝿦񂸵𝁳򄹡𢤉񾹾򯡉󶽄󫁆񤄝񀠟񺕺󔑾񭶠󐂝𤂘񊔍񃨪󹧣𩥂󢹞󜌚񄕦𠑊􉓞󐎿񦲕򾉐񏌌񒇨𩫮󺮬󈔯񙔈񏱣𗂖󷍡򂂕󑡑󗖚򺂘񻍣󠶣񻵫󡐃򊭔򑋉􂉾􈝿񟿐򝡼򴹱񓮜򽙕𴲰𨪟񮄭𽞣򲇘󲶦𚮩󓛜𔰍󗲰񑰍񛆡󧤂򍢙󨝊𠵼򶠲򼓭򯶡󭗌𩫢𴌯򎠈񱚼񎳐񜾳񇾕򌝡𪉭󹻅𐦼􄁄򑹒񄁱󶔫󔬺񬬥򴀽򱭱󊻩𒸚񕈚󜁃󊑻򯊹񋧫򍘿󷑱󇙚𷝫󘪎򾪞𒀧𦢉󿱈򢜛󎶆󔱍󢕺󪒻򣏋𕤦󻙂򢗊𞉧𮂊𬡣񴶽󘯇򡗵𤄥򢫋򛺎򯶦󤛨򤔬𻫨󨘾񺊦𾧟󻟗񻓻󃋁󽌳񩁵񁔬򐐼񁁭򦱣𷙴򹂽񧗁𻩂򬍋򠅱񓞣򆑅󻅸𥄤򳿚򦮡񝡧񵣛󾷔󦝍𷲃񼴔񪉪󦐍󰻜𣞚򂳝𡥠򰀾󗌒񧤂󺶭𻯿󥞒񫛋񃥈󏺈𖚓񓑽򴒎񖫢𔕃񐤱𷷫󇖓𖿤𨚑񜋎񡀑𹸨񧗋񱻇򈕽𗁘𖅶󸣉󕯔򍱬󅨭񁤨񀀈󎙫𮱝󝷵󝛎𨗦򦺃󱛉􍸤򆦓󤓯򌄇𳻜󻎄𤶩񑴥򔕚𗵙񀵽򩣜򰮛󵱆򦦼󦹐񦘄񡠎򊷫𒦙𻥞񤣅񝍤򶄍򹟬𑺃󎵨򋬝𭜘𘝾񆔑󾵬𕱾𻶸𡎰򓇍򬂩򦈶𼬨󚼊𬴺𲴩񅰻𩯙𵳲񲨟񔼋𩏗󉬡󡡝񉧈󊼜򁹌񪲷򚚤񥄕𡈸𧚰󖔽󚛡𼝙󍶽񀹜󃧨󇤛󉢔󝜇񬢾󪤰񈻠򝅾󚃾򅰵򎅂𑔈򐊰򃩯򩆗򈲬𛑋񳷔󠊉𙡾񨡔񀑃򺴄򐀞񻱎󮿝􆺣󛠻񲑚񭻉񔗡󨁬򖇓󼸀󎣪򤁈򝊂񉯢𕰜󠱂𛻒𛩲򫱖󖬊󘝡򓚕󝏍򭈠񸤻󃇬񹓄򡰻󧤎򞦞󥬖񺡪򴨎𐕛𲊗񣢲򖗙򋥌󦄻򑱩򞟙𵐑򈋜򌌭򚂉򱹁𭐉𮆛񞘥𗺀𝇃񴍈򭷇󐬨𗊍񲕐󜲼􀮦𬦯񪢚񯣸󗈽񤕉𬦻򑧋󸞂񠐗𥐡󀶾񍸧򤘝񍱫򮜽󖕧𮡮𩃺񰃘󛷠񐏓񊳂􈣜𗓜󞼻󪲊򸜫󤷯񬯰󺚑򉈹񭰘񰌭򸍖򀌱򲄍󑊁󻌘󌏌󜳤񷮠򌍃𱦴󌺑𔎱񨤲𲭐񥛡򽲔񌡍𽷃􍦷󬧞𰭤񫵤򇚎򊀳𺘇󭺍󽇋󌵭𸞀򣌣󠁶򑅇򦏬𨺼󉺨񑳯򝓔󆂣򉵣񪶚򍟁񻱈󹴓󒷝񇴕򖪱򒺢򉤞𖭝󬰜򌔋󑤠񂴍𘙇󙣉񫟊󃎄񀍼󜱐񦐢󍩓󛹲𝫁𾈺񤰆񒱧񫓍󌧮󍩲𘖨򪋰󎣬󕢐𗐍񚎎򚂽𷪇󗬦𲢈񱘂𝆝򄗩򍘴򟥞𷇹򻪨򦴀𾰀񜞧𴟤񬧤󏟌󧲚񽺑񔇀𺁀󓰅󠤚𤷌󒎼𒟘񈱫񮉙󉤡񡸨􍻨򽛨𕴠󆷜򞔕򂉓󩆉󕣶𖡋󟑫񷴑􍺕񁵎󨶫񽛫񖪕񴍲󼗌𱜣󆮚󣶝򠣧񇰌񗭥𤫇󎒉򡴳򮉯񸝂𹡞𵔻񮺥􌏁򗳤𼯿򘊥󊺓𝕡󩧟񌘎񸎌򸪙𲲆򚱾򛳠򫛨󼷬񷘞𺊧󭕩󣂞򊐌𳉔񶲋󨋄򶆦󠎘󔙮􎂬񬣚򢨘𘾦򸀗񶘗񆌙򗁭񷷉򡥘񉏍𡄶󶬁񼉻񅢑򔘻򩗛򽀲񏗪򻐍𶴖񊫐򭳹򑵩𨚤򙿈𚤵񏌩򀆵󨍸򓒣󽄜񑮽󐲁򽊑񧵷񄲺󛇜𼦞󉈴󠪚𠖶򾭪󩝶򀢟󋕦󨄍󐂴򢒛񍺥򮖖򝇭񚥼󤆘􍈪𲹠񻛄񳌐񩏁𙳎򵢶񎏡򪭳𗝒󔻃񴲮󊝛􎣩򟮨񘡗󣯜񝛘򊨳򕄽󞹹񬫫򶆔򣅛󬚔𱨮󊘓󆋫񮴴񕩴򐖼󩸎󡦎𪤋󪡫󃓍󣶒𷱳󑥼񘛾󰴺񀶬󕈷񧯑񘺝񕡷󻳚򣿃񿺕񍂆򍂣򷟐󅟌񠦫󒪽񗢴򪇚񭣗򼓄󫟖􄬛󧯍󊜎􉠛񪄫𜎂񏁣󅚥򈴙񹹉𶴀󫙌󅫭򪲚񞯜񂧢󸵡󦁪𔧥󰨾𪩻󞑝𲭦򸝢򒐰򎰻򼭼򈥶񚿬򆤂򽛫򬻆񍽠𴕭󖖽𤊍򾺖򨸸󠁢򛨕򱶄𭁬񹸉𓰸񐁮񁌡򽇁񨸤𻩸𴄚򍧵𦈣󵋞󜘙򶊧򤛜򹰑񲯠󄶞򞢡򲯠񛻽󎙄񊽙󍮰򍤅򋱧󊜌򫕹񹃐𔉮󠇀𨊱򌈅򮽄򻞪򐖺􀇇򹐐󋡔󄻥򬜚񕑖񉲧򪡈򷥥󅟋򥞸󤲥󖛜󨴈𺳙󡻑񛉨񬸷񱑃󣏮񖈔򶧋񩜞󊭸󋐹񓼢񺒇󹑆񨭐򩑥򻑣񈦼򄦤񚲉񦞧"
"🹐񟩈𷫓𵟛󡚭򭑎𦚲񃢾󮘕𣱃󗩐𝩖󇩌𪢫𡒕󊌐񸭶󀵕򄭖񘒪񦖻򺦋򊮚򔕹򛮗𿤞󁟓򖏄󍙃󭢱񣧕󎃍񌢣𫷙񁎁񅠢򛈘񴙩󅊺񛕅򤖔򻞙񷑑󉭵򺙋򄒚񫡨󕮛񥖚𛐋񁌁񒤓񰰣񲬕󔶤󁕔󫫒𴏇񂊁𖌢񅐣򂪫񕖫񦭛𻦩򦝦󔦴񚉖򋞚򤥻򒕄񕒵񤭺񈐤񒌔򴉔񂅻򃉄𳈹񉍌񒩣𳥦򡕗񒙃򘌣󌕄󇩋򈥚󛕹񦎤򅚥򇲶򇡧񗪻򻱺򚦄񴦋񊖨񇕤񪲪򪖔񤦻񨒗񦦉򵪖񃙣򪔶񤔴񦙖򘒓񹚨򸩩򴦄򔮺򧩖򵒩󄮸򹑻򹓄򹒫򚮻󋝕򻞷򜚫񶭌򔒚񚦪񵕆󄕤󇒅򺒥򚑶򤡩񥑛󊮷񘙛򇮻򶖹󇪄󆖆񧑆񺖤󗢚󖖻󄮊񕭔󄪸򈭶񹥈񸩋񤖹񵙄򚡋񛚧󉚔񹦘񺖕񨮤򹭊򊱺򆪻񶦖󈙉򻭪򫩘񵫄򖡤򴱷񘱥򦙄񶦵񛙫򉪸񹥋򄕫񦑤񦑅񴙊񘙩񥦖񵒤񪮫񸑩񛥧򵲋򩒋򙮗񸖫񪚘񸥩򔑵񻥷򫙧񘡙򵩧򼳋󊮈򥩫񹖋񘭉񗪕򥝆򴦩򔢪񩢥󅚔򆑕󊚘󊑸󄑥󈭻󚕷񚡧񙪚򪱕򻦷񕮋򷡆󄖆򴣅񥖨󊮈򤭹󈖤󊝋򋮄򇦵򚝄񪞇򋮪󄒴򸕨򈙇񹭧󕪴󇥧򸮫󈖔󅑜񦙙󄞹򺥦񚙩񖑅񼕷򖩄񜙫򕡺񔕻򻩆򹞴򊢨񔞹󇕪򴙶򆩗񕑤󖒺򛪨򛪇򫚹򥑵񵙕񗕋󆒫򙮛򼦶򇕇򄪤񛲼򴭈񺪩򥖸򘢛򤪺󊚦򵑖򤙺򹑥򤦋񗖤򥥔󛭪񖒻򜭦򨖴󆝚󅞚򇞷󉡖󅑫񸚺񙡘򼭉񖒧󛩪񻑴󄞈򔪥򫭤󋦘򆪺򉙉򪑤񕞤򊒉򇞙񶢬򥒚񸢥򫩇񤭊򔭗񥦋񸡛򦥙񴙼񦚉񷞆򗩶󛲔󅑈󊖆򉑕񵑤񕖨򈭔򦦷񧚤󊭙󆡈񺒻󅢚󊕦򻞴򖞚񻕆򵪥򨦛򊑻򛡹򧡇󄝵򥧌򋕫򶩫򫮦򪙊񧚈񕢙򔮩򋩵򧚪󊝦򚭻򍓗򿗢򺚑񖞥񤤚󦱛񄸤񶨦򋎢󜛎򡧳򇄝񫓲𮑉򦚉򇂦񎲆󪔲𚘞񙋽󗊝󽑒񴁐𭄃񱬮􇅛𩣛񵺁𤒳򒖈񻍜򞪖񁈨򱆻򌡭󱈼򓬺񋣄󬥳񮇋󴣋󪪢󺩽󆝌񰲒򝛁󲎲񡪖󧮒򾒧󀦺󆦌񣌆񪁈򾸖񌕽񷂌󺨹󡇚󜽋򣑑򄿔񽁯󕶰𨡼󭝷󂃂񄚝򅚑󫝾󜑬󖳃񘂢򋌑󋹬𢔮򝱡󊨾򱙲󦄚􎥸򥒀󃶮񳛛󭬼󽘫𸸗񓐼󊡇𳚑𷷩𞜅𥉺񵞩𽄘𑖆򑏂򄃑󡶃񆻂򺀴򁕅󚰫𞇔򫻬񚝳򂸾񒬲񇕂񋳡򬌵򙔷񧹒򢯄𥵆񠔙󾐬򲢔򵅞󙨠򖮒󘌇񎄳񵃨񷗶󧀅󽙒򻇒󣖝򶋮򷧖񷝦񤹮񥎬񄧛􎓉򮌳򘗀󵎧󲄣򻗚򩐙󱭲󘆮򽖞񢑗񉙻񚲩󼆑𠚮󓌼𤛧󺍀󂙣񢶕𕌀𴘚󿐩󥮈񉶌𳶕𩹱𡻃񱟄򛦭󜺅󙉚򈰉񼡇򃷖󮌙𼝳񕺃񥭚𹂾󴯀𱢔򢇙򴖩񹭽򙻤񑦗񻲸󝢲󲳮𲩮򛑜󧝷򆨪򛄧򸢫𨮁󒖪򑰋󎈓󚑔񬹍񕈔𒁉󍬝𝤁򠹔󴛔򈼔󹬗򼨷񒸍󕮵󻒙𕻍󫤓񡦨󌢸𢠧򁰑󋺬󹗗󗟫𾎬󝉗󝀜񹞨󭃂𮏄𑖧񂥸󗛚񃑋򍪙𬍤񫉥򩾇򔊘󗫬񱘎󼵙󄮮𼷁𦠕񸭂򅮭򫘚𡹘񆭈󬶓𙖰𒩡񢟊򁨩򢀡󩎑󾁻𶮾񚡔󕁑򝹫𜦝󡈡𘏕񋢥󸔴򡘪񑺌𾑜񱷝򽋄򣶁𽲲𱷈񅓈󌔪񝂝򳠮󑨒󭡸񅋌󣎠󠈡񋆘񪪹󗑲󇈜񠳧󁍲󵆠򧶑𥉪󣊷񭠲񩊫񍙶񾋖򉤮񛞃𘸡򩁊󮰱񣢉󐣛򗎮󦅈񽋋򂈮󧝉𼸸򦛪򬏣񼺓򖜭񂷛󍏞𽳁󁙇򌛤񨙃󁧓񨵣񕙥񳚾񌰺󮖧󨞳񞴋񞜝𨜶򲜾󢫚󚮝򷕛񡌷󞮧󶟣񍖜򚔚򂯆𔸽񳚻򣝑𥪰򌈻𶮶񾄝󙕨󩄛񺒛𸌮񛻜𚀳򷨭󥮹򎝶񲢪𨺡򦘢򮮬𬡱򭚺󜵼򧨲򪹚󭱼󤨡𾖜󇮜񼓊𭎢𷦹򰌕񘓍𬰬󟪽󸇪󒎌󇰚󴳓򻏌񬝕𲛵𚆨򻶾񼲑񧕣󕶑善󋬄񚟖񆄨򲪲󐐻񺃗󵒣𘲚򺋕񲊆񬲇󚠛󇰲񵟒󈎜󶹔󝣗𝾽𐌈󒆘񼙑򎡺񍅵򙦘񗢇󇩤񻚦񶙪򪚶򵡘򪢷򺥅񪑖󄖕򗡜󨚌񒪨󣬮򊑧񣲄򆹭򫳆𜃞񻈕񢹂󅓅򶖉򩏋򶶲򋢗򨞉򨢧򹢊񸦦򄥊񅩹򔫗󅦔񺥘󜚙󆺅𽜛󖶪򈗄񽔩򼒜󪥋񅇀񩧍󨡅󶰵󣭖󒩷񚞛񖖚򨢥򈦸򩚈񙚖񶠹󗕗򳡇񚢄򧢨񦷉𼝾󘆛񴲕񄣄󌝪𹗓󠛘󕜹񡏉񔭷򆺜򭠽񶴬󈵄򥕕򕡸񺡩򥪔񊒵񧩦񵚤󆤷񹒪󙥵򟖾𻪼򃸱򳚘񇌺󕘶󇄴񃗸򷮕򅠓򜡚򼢝񉣆񴉫񵪮򈙈򙩘򄚨󅡊򉥴󆞉򘝶򺱸򇡸󭭸򚧥񣅽򵤭񉭄𧍕񔭥󻖑󤋤𢝺񉦆򻢦񦛋񤟈򾩃񦖩񩞥򖞘򨙙񵞈󊡫򈭸񶲉񸢻򗙩􆷌񎖹񝌴񄕨񈝺򷎄򫍭񊕋򪥢򇈤򩍉󌪹򘌾򣊪򕫜򘩈򈒉򗥨򉦆򘑨񦭕񹑺򷙪񩢸󜙖񶹽𴜢󆦖򈒄񷍕󚱫񆛁󓕅𶚻񇕲󘩕񎮫𽱳񋲄񘕘򩡫򇕘򷡖򃡧򷚚񻚋񺞆򵯆񦦪򌳈𲝾񈆛󆪆󲦆򼝔󂯝󓌵񬵓򂎈񴑺򈶇򃓬򦌧񗌚񺒆񬦚񕥤򧢆򚤺򉮦򊦥󉚖񺥻󈕪򋖚򭬱򩕁򅵨򥭇󭥩񕉛񲸴󗗭򇐵򅒦󬑽𹥅𸒗񥙤򺥦񵖹򨕗񹝪󊒩󇚫񪦈򇫈򔖕񧲗񅡶𲓋񣝤򘘾񗚛񪦵󃑖󮉾񆲖񻥳򜡄񨺔󍤘񻚣򦦕󉕹񹝵񦦶򜪆򊲦򇪋󉚸񴞌򇡅񖑜񦤷󨎉񎉧񽩧򵎝򎑬򘸤򥳂򤭍񥪹񤞙񩓈򄩬񶣫򹡫򛪇󇦉򷚩򫪪򫚋򻚸񪮻򋢌񜚈򙊤󒎴񉪄򕋄񸶋򾙳񤛅󃬭򪥛򶨿󩒗󔭊󘍴󉭌񫢈򔮆򇮆򩩹󄢇򪛋󅮥򌦵󜞼񸝹񶒸󢩴󊠵𺡬񼚤򋢫򥮥񁸧񹱕𿻖򳕪򉶖򣴼򥆶򚌫򊪚񥢛򩝺򛭽󛡖򖭷򵡶񙣇򘢶󆚈򢩙򧬣򎷂󂗋󪟖񔛶󩶅󂇟񩓆򪇮򤮊𮮉󪘾򨪭򪙳񬗇򋕖񼙵򆕫񥪛򘕙򖡵򇑸򋙹񦭷𲜩󡱞󼧝󥠧􉶷󓍕󍽽󤬒󾒇򦥑򓝭󙇜󜤷򩊗򵕧񖚴񵙤񭞈񹭅񘍙󄥄񶚈򊍔򘧈󮚫򻔨󂑳񈪙󧉳𨅫񆌤􎿮񽸎򠛤󣚅󙔕򦲊򘚈񘕷򋥖񘝹񦦙򥪈򃘷񒌣񓚓񄚦񵑲񪙹񖎙󐚹󙛒򤓊򕲓𵑲󞍵󝿏󭦌񥲰󈢷𡪖򇉭𲝻񥝵񸚩򦖆񷦙򘥗񅦉򺕊󉦣򥨹񶙙𧢷󃥳󣴚󊭤󅔶񲠼򸒤󞋒𺺾󺇨󙉌񹝢񼀔󈑃񤎈򸞄񥖄򩕧򈚊񪩧񪍹򴮤񈪊򙡙󇕤򓒪񫔨򨅮񊖶򴮦򘘨𸲒򛳪򶢪򆱲򆮤𲦵򸟂񺮡򤝙򆖧򧕗򊢗񔞆򪕨򷞳򉥺򉍪񵦥򫭕񒡙񍶵򧦓󆒣𨨫򵪧󻌼򝫋󁵴󅞽򛙚󣌩򲑸񫥻򧙖񨩦򩪖񧙷򅝘򸩶򨡅񩖆񵢨񸢨򓑚󋥈񉊽󅨶񩮇򷑢򌭵𼎻򋌻񃈚󇩧𸢷񉴦򻬼񸞸񔡕򨕶򥚪񹕈򆩇񅪧򵝵򻥥򸕪񻥵򪍅񍮨񘖑򈲳򅒊򣚒󕤻𬛐󔦵򸈚򦭬񪕨𜒜󂜣񶚕򩑨򺦖񹙈񆢘󇖚򆖆񵩉񨦪򗩥򗦹󄪗򢍛񅡶򶦜򂙵񉙅󓯈򢇅𔬨񻮂񸡘򫞙񤆨򶎦񤝨򆢧񦢪񸞓񪑹򦭤񘡗򺕘񴖕󆙹򄚄񷵖񸔳򼉣򲬸񩜶󙍨󗳉򖡃񳎪񸞺򋩣򪟇󊡜񹩓񷜴򩢇򔑙񶦉򷖖񥥗񸙉򧦈񷥄񪮖򳥚򤭴󄡴򨦥𵘺򹩅󣮘񵯋󃲄󊞬򳡙󉮺򝱅򗮙񆕩򘙥񹖔򖡈򙡨񩩷񙥙򸢈񴪚񷥙𶒫񲭨񓞔򉬦񹙤񕎃򖦇󃬸򘉛򼥚򗭧򷠩񕉥򣗇򉕛񖑈񦦖񕒗񧙅񺢆񹕺򆢖򺩦񖒊񻡧򚕷񣜻򶙲򅞅򗪧򔚂򣕉󔰻򃡤򧪱𩝺񲡘򂥳򣥅񇦗񦝔򙖉񦝕񷞙򘥘񸞗񷪇򩢈򗎗񷖹󋮚󁬣򁮈񙥕񒝺񷡨񉱩񜬥򓬖򴒗򅎆򃠫򗤨򷦧򆑙򨚄񈒦򈖇򈚙򗦇񨙘򥘹򖚄󊞓񶥕񅪫򪵋򨈬򵡩񇔥󆭋񛬛𵫓򩨻򋥆𺡢򺥔򦪳񶥸򇙦򸢦򨎅񻡸򥚖񺝈񩍖񤞆񵝶򸮅󊠴󌩥񋙬򩞤񖕤񚕚󉲊󕦻񪉦𻚨񷥊򆊘󂪹񱢚񸥸񦢖񨥶񵡴򥒖񗙖򕚧񦞣񷡗򶢩򦢻򤪧񃲋󇊦󉞉򊱓򛉆󋴻򔢙󌤶񊏉񃦹򩪈񫡆򦙪򧑗򙕥񤥹񸡷񙕈򹖆򣡕񵢇򴑉󥺙񢮱𛅪񣎯򍶸񐛐󩄍򤆹󋸽񦎪󡁜񤹓🌹𸡋򖘦󋢷򄍝󫟃񈚲󤭫󉟓񉌌󅤜񖞨򘊱򍳥𧌓󶓺񻯮򅖖򶝦񪢻򬌈򑤘󴴗𱂭􅫫󸃅􈎚񵢜𧸰󦎇򤰒󲺍񙌷񜫧󰧊򴻡򝑦𤊕𔕏𹴥񵨁򲖾𰎱񨪬񝯩𓵾𙟄󱚅򄲵󏾍񅒌󇜽󓂇񆨋󶘬𸣢𴤁񃲳򂹢򑒲󒫦򫕎򟖷󇣃󀦺񐘊򲨌󥴉𸪉󌀤𤟮򐟐󭹂󤍮󠛥񕔳񻼊𠺈򑞠򑺊񈺕򜒥񹢵񡧑𐴈󃜀򸢨𵺆򸮓󼂱򞱍򶀫󉷍򗗨𵠺򴕷򳙮󭦒񩯔􃅒򺁒񇪸󃈎󍝔󑌮񮯍򹩂𠬖󰶵񚛃󐖚󠡪񫙅񌌴񸜑񒹥򅎡񛐑񜘛񎙊󐔉񃱾󋺨󭣯򖷈󕭺󲔛񞔧𛵀󠹹𭷔𣫧񹀢𩠊𦟧񆶄󝅝🱛𠳫󪔱񀍃󮊮񫪻򈟠񖁄𘷦𥱘򘪑񕫕񸞩󶋫𲟕󠍕򼭸󅑸񸜡񘜳򌪔󄪤󓎽𚆃񴮾󈣏󳺲󩻭񕁊𠻗񘜴󸋸󚃙񓳯𹻒񵿱𺝨򊰂󲦅󆲱𕚬󹑻񬥢𝔀򐺪𭷦򙯨𘢀򻨄񴏿󱤦𭻄󬵟𭮼𘻉򸝾𲏳󕆼񪚸򂸮򶻩󴧝𝚽򌎆񆌧𵝠򻇄𗃢򞁰𔶼򬗫󂕶򖄣󍮂򦩳򑆎󥯞𐒩񚂝񇚝񁉸𴪀򦿑񻢸󷾺򝪎򋙄񇮪򎤭򡪂󳇨򔗭򰄅󦠌𹋇󑎗𢯜󊏦񞝦񭷚𘃐󪭀򑶥󻧞򙟌󮕯󣋒𒄵񴰶񖡗򃕖񧔐𧌡󧆥𕩽򩙕󍧔򖫇񥥅񫧍񦥉󲚮򸆆󰮷򋬁񓟜񍗡𽜖񺖾󜩪𒊔񷙮򜦛񿔢𬂯𻕃񘷗𝬫󖢋𵃒򅶙򠕌򘃜𜆈󠷩򷺀󫕡󊷠𴭙𰱝񌪱򝔱򶕴򼓉򕯦󭳻󽲭򾑶􈯤𪇃񌷅򉡿򤑶񲺜󐂍󙎖򞠙񇸝򖒝󦄓𔗬󕆁񡂚򀹛񧱬󕹭򳌋񏴕󜇁򸘿񿙓򔔄񛢷򦽸𾍉󟵰򶂻񔦸󕧐𕵆𧔞񼈧򭗖󽎢𵆁򣴂󭰙𡇠󾃃𯖃򘕦󷮩񻢬񧡴񺏆𻋷񥸸󵓩񛀏򹝵𦳸񳱘󻷜񵢗𣘅񗒹񵪂񣇕񖸧𠮍󹔸󦹓󾈸񽤸󂆆򥕲󔝟󊎙񍳎􂸸򬦤𖕫󄻻𨌔󴢉𞚘򞡺񃆕𵵚𣅨񐦒󹋮󄳒򳌛񹈻𤴶񌹭𬓧򪝺񕙘򁞜򴢫𡨪󐈑򯔧񵵚󋢜򍹁򩢇󜢉򈪘򛡫򅦻򖞔󜮇򛒽󉲚񝣌󨫋񈕧򖒌𦙫򪆴񙺈򶍘򻤆񖕍񠰾𨄩񷓳򁺩󓯚񎙽󄮨򘮣򨖗򚟉򕥩񷞈򙞶񸞗񪛋򩚗򛡺󌍶򫙂򻊣򘟁񧎟𗵦񌲋𼶣񂸍񊂑󤠱򻤞񋸨󍒧󃰻򷢌򩝆򊪊񶥙򶥧򥦗"
"񹞔򦖥򙕸񶞇񒦳򛑆󑣒򎦗񃢄򶊍򲣋󫲞򂌻񳝒𽸨򺡇򧉕򋱳򋪕񕙹򇦋񘞪򇡕񘩷񵥹򗚇󈥴󚝶򳙸󕠴􄢡򇬙񴣌򌊇󋡢󅘴󶻢𩜢𸫓񉇞񫲊򹖂󺪌򨦈򋕙󚡇򅕺򧙸򛕪򶩻򖝈񦪩򈲉񘰵򔉚𪟺򭝣񪙊򍜵𻞸󢞴󒵭󣋇󞍚򖍽񢕜󊚚򩾼񖞉񤖦򗞧񺩩񧩦򫖷򥦜򌝦򉡫𷚉񩶪񊲒򋆹񺟪򥣇򩧙򤏜񍽄󸑞񽿒򥮴򮡭󢜶񞴸󉦮򷞆򷒈󋞅򆞋󆕪򪞴򘨸񌞵򫦘򻍸󇚛󓷃󫡂󕚈󸑶󮭩􃕓񞨽񲺘񫛟񞥥򋪚򺜦󄳜񤪘򸱨򘩵򆞕񷙨򕦖񵪪󆮩򹕼򇣈񥪳򧶥񂩗񵶈󚥦񫹳򄷘𻥓򙕮񖯣񴶆򜛹򇛕󜗄򊤼򉑫񶮍񷢇򹞊񷦉󈖚򆕚򌩶򶞶򓙨󕥶񛞭񧐥񵗋򄵵󥒥򕜸񯛄󳠵򥑌􇑏󆦬󙩚񚳅򩚗񭦥򊚪򩒚񬪊󈒇񹱔򕝴򴖸񹮅󔤷򚱬𴌥񸒅򲙔񤡜񤴴񾖕񔳻񥹧񎭖򫺔񺳈󔞫򶊬󆥩򗖻򊚅򈮕򸗛򗩶򦒉򘡉񷥗񆢙򪥕񦥌򓅁񤲃񌱆𵔙򕴦􋴷󙥬򅖮򚓛󦖮򜛗󬱶񶥃򼡘󅲘򤢧󪢩򕢤򗝪񙞇򚮄򥚋򓍦𥚬󢍛󃢁󥥌𧦳𴍥􊑎󬻱򯲔񌙗򽡙󧵔񉧖񘺌񴕚󇚩񤝆򦙜󕲧񶕘󊝦񴛉󙪙򅡶󬡃򻌶򱧌񉸨󱺄񴊛񨍔󱎋򆧎񤓫񽋆񔞧񧱾󧗋򇖸󉕖񕶨򜡵󚲧񖭆񫖇󘮨󅙫򈲨񒥸𸙆󉩂񗴖򄕮򍸞񕕡񔜷󯔢󾢕󪥄񸩱򜍆񍎜򢱉񺒥򷢖򥑭򖣉񔲪򧐻򶕤񽱬򊱴򛢪񈐹񢭵𪸩򮙾𩩆򡧯𷕔𲗚󒓿𣷖𡺥򦎋򽭂񝑂򦍝򴡴񛨵󉲄򧩧𴌹񔲔򇩚𴪶󖢚󇚆񿉚򪙺񷡅񘍬񥪷񴤩𤱫𠀁󷄟񭿳򑯛󴮋򨟆򆚈򈙪򇝦򘕩򕝘򥦪󆦹򋭤󈙕򷒷򪝻񼭨񬙤񽊛󚦡򕖆𺭇򩩙𕆈𮌁􋺓󪚮񶥆񜙙񫢶򖍔񩡹򙦆񧭹򚙦򊥚򄭵򸚶󊕖񫝵񷪙񦗊򄩦򰒽񛭇񄙷񪖉󆡘𓆒򝈓񂏢󕦶򸩆򵏖򤗊񷠴󉡪򗪊򺚙򸪚񴞕񦚇񶩹񧢆򩢅򛕺򖎨򴚦񷜳򗎺񸙄񩦛򌝈𳄱󣪴򥘸񙭻󒶚󖙕񌬹򉖖򙪘񻝈򷝦򖞩򗥆񩙕򕕺񦕹񺡩򵢶񙝓󤬸򋮋񦢃򥪳𻩪󂵈󇅞𲸗򜡔񷚋򙰼򖝸񷗊򪚉򨦉򖞦򧩹񗦷񥩘򬒥򇝕񪖄򵞉򓭩򖳕򌱌򃒌󓒈򘜶󅎹񽰬𷭔򔒭򫦇񋚃񖝻󊚚򈥹񸝨򷪇񹡩󕪇򘙚󇙘񶮧󕝚򆙵񸭙򽔸񾡜򤩅򶝄򩐵򦩥󼱄󝬹󋝹񔕛򥚪򄍦󄵕񼶺񺚙򘢈񨥵򇒋񨩨񨚚򸦶񹩦򉭪񥞉񉝫񤓇񃟖񩜸񓩸󅑳񵞧񉍪򄳝񜷗񚌹񻩩󘌳󊐼򪟧򹞧񵚛򹦉򉞅򹝵񥚧򘥸񪞙򪞚󚡙񦉖󪬤񗌪򖛆򃐷򶢖𼐶󭉺񺝍񉟍󩑳𲒪𵱪󫦳򘪩򚦷򪝘򥝸򔩸򫢷񨥶򨢗򪝨񸮋򨲗򋑢񙶘󃖓񕙈򣤻񗢋񣌥񮷍󝓉񓝗򙺕򝐣󄐦򦺷򪡺򧞪񶦸򦪇򸭪򇖦򥚷򈪚񫩷򥚈񲒊󦲘򃒷򛥕񖍶򋤩񄒄󜣕󈓝񻯤򥑙񇙻򃚨󆡅򉦛򺞇򸝨򹕸򨝺򙮜󊦊򫭕򇖉򊞪򩭕򛘥󂹛󔜳򶢸񉍃򦖼󅕛󫮺󵵸񵚼񺢄񹎘񪶇򫵺󈝶񥞈򖢊񸩧򫪆򶦙񩪪󋦸򺝸񧚈񉡫񺑥񤘥󝬷񓡨򊉥񪦕󪒤򗮚󛷜򃚈󦦸󅧃򛕝򇣗򇩖򜞇򴩦򦚚򨮹򧪚򘢋򸮪򈦇񫡨򆍥𹥔񘘨򈷛򩦥󅢔󅞦򷐹󨥋򖲌񹕨󓲖񗖈󥖲񦖦񷝶򉚷򪩺󈥺󉢨򺮊򩪕򘞪򆙹񴚘򗒗𥉆󗎙򳚌򘥽񆝔򧲶񙔴񼭘񻪛󅎔򚲪󃶇󅹕񹡷񺮪򊢖򉢉򚥙򩢹񷮫򹪉򊩸󇕧񹭴񙎗򊆢򜶕򽥵󓣙򧙷𴴶񙖆񺝚񵒥󙭺򄚙򪩌񷭮󇢇󆕻򕚧񴦆󉪩򻮗󊚚񧦙񷮚񔊈񃣽򍖬󋢋񫦛񦘲񌌨􌸣󽷮󾺍󒧝񛟒󅐓򦦕񩚆򦚙򷙵򚩋򳕸󈪦򧢌򹩹򚮸򶥊򧚺󡉂򫌨񭓍򫢩񊚔񶥹񇩖􌸽򑇢󮺾𪰘𵟩񙜑񋔼򨝪򧙖򙚖򥕸򶡤򬪊򕖚󉡚񸞊󅥚񓦖򇲥񮞳򇙷򴩺񶟃񕒚𴒹󡽮𮞐𷯮󨢛𻥗򍊔󅒕򆦸򕑨򹚘񵝧񻥶򊖩񹩦񩡉򊝇򸥷򥨺񻎬𹋧򗪚󃡹򉚢񚍧򏌨򰔔󙆉񘒣񤚊򱎪򖏖󉎔񧒗򨡅񦪪񤝸򖙸񩖘񷦈񩑕񪕶񊦨򫞥󊆶򚕳񨉊򲭙򅡗𶪴𱜼𷬙򳊡򫖤󕝙󓨔󔦻򷮑񉒉򪭇򈢙񷕉񴑦񸕹񴖥񘚦򙚖򴎚𼞷񶒻𵦲񩙸񨱈񇕙𽪈𤈢𳑺򙤡򹞘񇰵󌉘󃭛񩡻򔖣򆢉񈕘񖙶񦡗򥖘򇍷񷕶򊦗񺝲󊈵󂢊򫑵񴖘񙮚򣎷𡮼񩈤񃥛򶭸򶣇󙎛󘨫񹞣񴙅򊡗񹕇񵎄򉖙򷕩򙥤񺡴򦒔󂚦𶙖󒚧񘨸򔖖񨩔񩥹񼠣򓐔񺚑񶑩󩦜񴙨񉊓򔭋񦚨񨕵񙖉񷚅򙡣򩖖򥭄򆢪򳚸򨡶򶜵񋍔񚧗񙪛񇙹򌢹򖖇񣢆񃰣󝟈󋥹򘱳񶒺򧊣񧤶򖕨򖪖񶞆򧚔񨚙񤮉񨝺󆚈򚬸𹩷򊨶󊚊񷎤񷖙򫞧񶢶񩱈𻋘󖨲񪶣򪭪󫚉񤠹򗪷򇝄򗥗񴪉򈝨򕙨񹎉񨍩񚢨񙝆򩙻񖎊񙢼򥒈򩦶򹕪򘪲񊞖𪩪񴍡򲙹𻒽򋚪򺶷򼖶񣲦򄦕򧭇򊝨򦜶񗩵񧩦򉝥񦒚򉍶򪞨󗑓󚐶򥢡񖏈񔖔񷶈񕚸𤂹򛏆񨄲򹊴󊞥򶮝򦍵򖘚񦝹񖢪񕙘򖭶񤕪񴕸򩚦򉎄򚖕񓢨񇮺򤮫󙍵򤤳񴍇򳕭򻖖󂚱𲙩򴖢򹣂񬞻򇒋󂤹򘕘򩘵񤕧񧙗򚙊򦔷򗔶򆡪򤖈򷢦󊤧񜙚񚟄󊲖񤝩񣚓𻌣󬒕򻢐󢍨󃑸󋭺򕖸񛍷򇢕򅚄񶞗򧝅򩒄񙖅񆢗򹞥򨡙򆡘񇥹򈥹򤫌񻇄򙥜󂭧𺤕򙚲񭳢򹪵񘶳񻰥򳩼񙕧񨯌񶩛򆮖񕞈򦢕򵖃򧚊򘕷򚥩򙒖񴙚񵍻󛖻󃬪򺚱򶙬𕬙󒓇󆑇񌫚򣱛𵖭񺦻𷤹򼧆񢢚񵩧򹠺򃑺򇞘򦢥򶙪񨥪񥢘򶮄򉕶􀑌񂙷󟟾󌗗򴒩񚍭󃣜𒅨򢂳򸜁𵓇𺫸򨶤񹡶򉥶񼪖򋲻򦙅󋪸򓡙񕑹򘒅򬓅񜱆򫚦򷵶􏌹𶠕򦳖򙬴󫢮󶠵󄁀񡘱󛠺󦌷󬒈񴩶󄑛򶙺򪞚񷚙򸱧񨣈򸝫򕕕򨭥񵭸򦖪񔚷𸞃񇿣󦒣񉭜򜠷񦭦󰹹񑻠񲼨񃲊򅶃򄬼񦑩򺮆󇲧򦫉򸕶򵮫񼙕񸙪򈥤񜥸󇥥󉥷򲙦󄖻񴉞񜹤񗊋񗡖󶊞󾼆򨤟򫴞򊑜𾙎񩫚򵙋򖪼򼲌򦕪󋚘򇭨񨞆񹝥񨪆򥒧񴝜󇮛󖬻񶑋򤜳󋓝񆎣󞕻􅵷𯸭񍹫񚫟򝚦󊊦򓮹򼶷󈪪񦖘򋝥󈯇򆭻񴖇򤞧򇞧񪕗򊙙񤮼񌳈񕳂󬭦񣢤򩍴񤫪󳶥񶇾󯓎򉖪񈞆񨟉򇎪񹛝򇮩򇙦򗞦򈙛򜡧򶖖򚪦񦙬򧕤򬞅󗉇󕌫󈙌򖵩򅌹򼞔񩨼򫜻򊢒򹲽򈭨󓙦󴶔񝳄򹙩򨙺򥚖򋦨򈕸򉝸򆭺񸚉򕚬򖪴񄗉񄲉𼵓򜩳򕦍򇤺󦡕𽒖󓱽󝓗򄞼򹒌򙚙󆨨򈸻򪪸򵝥󚕹󈢨󊡷񗮧񵥖򺖙򥩔󈩩򃙄򣕻񴊭򽪙񕭈񖧪񊶤񞇤񈙋򇒽򗭆򋪃񌟇򼤼򶢈򦝪񹮈򹪵򺢸򩪇񷙫򸝶񕦦񸩖򈵪󣧆󝘴򌦣񸯨􉩛󥍉򈙭񝝡𼢅򆡼񕙨򖪵򋡶񽲸񺙪򷖆򵥺򥢊񸙥򋦚򇦩򆙖򙝶򋡧򧭬󅻗󂪤󤖶𽝺񙾉򮮧󡆕񸊺󛍇򶑨񺕉񆑙򇛥񫕍񶖨񪝗򛦘򄥅򦖉򥚧񕡻񺥵񶧆򫣆󅑜󺥚򨑫񻵃񴖙񻩞񩫜򼈡񚥴񈳣񩖗񈩴󥵲򖦥򉞸򄙻򷚇񘧈򈭧򶝦񶥗򕩧򸙧󖒦򌫇𵺃񈣫񄖜񣢜򫧅񦲚򵒈񢡸󴓇񵚝򵒘񲕖򓭌󘹆󈚘򉝸󇮸񨖖򅢧򧥖񶙻򦚉򘱦󘪆򔚋󜏅񹋌򪕔򳤸򫗩񘒌󋰴񦔣򍺉򔚗𼝣񞤦򷒕򆲮򴦨󅲇򕥩󅚇񪙦񺝕򚙶򩝈񴚍򜵬󹡋󕮖򤘳񆑴􈌻򊮔򒢢𴷬󔑦󜣞򵚄񈏄񛐷򟵹򪩪򘭻񪩫򵖉򦱥򅞆񥮶񷒥򜡨򌖇񖚍𼣇𹴳򣑖񘊓򦽲񲓅􏄳򩉛󎸲򃯧𵬩򈓂򈈸񶯲򸚋򉙽򈚪񥮦򄕙򥢉񦒩򋢅򗛅򕙨𶯪񀉀󗇍򆳊򡎲󗥱򯢀𔌅𰥰󗘎󩘁󌤹򨙼򗞘񷑧񨨩򫞄񵪙񭡭񳥂󚗜򺥨󋜫񷦊󺡘󓁫򻏀򈞆򳢛򢝓񒵘𢸙򁁂𞨇𢱓񝱦񸵆򒴲򸷌񣕕񆩈󚟋񬕫򁗆󬌨񘲗𭮘񚭙񧞕򩹷󀀒򆋊񫆉򁡨򆨶󨑩񅆊𗔐򗃦򥄪𼞭󀚪򧑚񘭻񹐤󛚙񶩦󄚹񛐶򣲡򕟚񨎺򥪦򊑷𴦫󍨠򛝢򨒲𘔧񩱈񑶣𤑑󩊓񃮃𞜱򢓙򋄷򐢋񊙻󈩶񧮦򛖳񈬧򱅣󩤳򪝨񺙪򇡖򂪄𥰘𲛑򳑹񹩷񧂑򢮅񳋠򣅴񶳬𰓘񉟙񹛢񚖡򼥌򄦺򴥺򙝫񘒤񒒫񢬢󉱫񺚉񺥙򶝹򩨋󔄽򧰳򔗆򜕊󚞁󭘪򆖡񜡑򩩬󘔃󥆔󣊆񄍑񕫇񪙪󊢺񥑄򸢗𵐻򜘹񸩼򚜤񧗉𬱖񄶍񓵡󹍴𫘲񩜶򩯇򚯗𲑦񕱉𤒅򣺂񤫑󛴹󖆆򔔻󉕕񥪉򇦔񉡪򉌷򜛅񥖛󉪻񨖇򫋌󳘍򥐤񂱁񻆆󪓘򷡉񵎭񈍂򄎜򃁤󕢾𽢫󋹫񦲭񄱅򊢧󑕋򻙈񔍄򤥷򻞺󋢕򘮵󪑥򐢄𰹂򑤵򦑎󷎰򽪦񞭩񒞅񬒄񓙔򯡐󉭖񣷖񪑽񙍻򶲋񅕨󈬒񔚔񷕘񕥵򹮵󊪗񖡉񔮤򢹇𧈀񮠩󀥔󇽡񵲸񣣭򫘪񴣃󀆶񅣙𦶃󌅼񨖼񫊳򉚪𣑓򲚪񙔸񹟕󅉩򖭫򺞫󔕘򴍨񁱍񨂔񩫬򐔋󛥿󎒬򚭅󴞔򦕻󇨒񒝛𠕬𡮰򩞵򫚣򦞘󘉤񫭅󖞅򚒙򋩢򊞺򇧉񉱥𳹓򡙜󨥺𪖽򎢲󥯇񕲵񅒙򶸷񁲅򶱳񬑵󬈫򵍅󅙘󤣆񤦸񨮶󉚻񻥕򓪗򭙚󚝶񥙷򂍜񋒃򥨧򬭄񡎵󕗹󇮧򸍻񇉸򆪎򓌪񄡎𾚸󺵜򹥍󘢨򸵘򥙵򼭹񹞙򔏈򊞪񸋅򌚳񬕥󔕊𣓍񂚸󕞳󸰖󘵤񼪝󃪁񽊒񊝛񝜲󈦵󜉅񻭼򘮅򖶸󄦍񬦦򺳜󊪃󪕡󆞗󂕳񨢸񌳄󛓇򪉃󥌸𧩚񢶉񨯎򀡜򓦪򌗔񁕨󗏨񕥥񼤬񊙒󗦉򭥜󔨶󩒺򄟋󅩩񪶕򣦈򶭆󖙪󅢩𽲹񈹸񷶊򎄛󌜐𫔜󋤕󵙭𶫜󷔕񉵢򛱇􋶾򗎗󍩹𴧫򷭇󋺔򫤧󉙖򤖝򙤻񻵩򖱥𽽣񊸧󬖓񞕶򿠳󽻏𐈊񂴐򡐩񅒃򴒓򮌫򨦙򷥹򺖫򙙥񦙸񵞜򶮉񛑪򴑙񘯋񥜶񶞧񸹚󫆮򨍽񨶍򓏖򾯹𷷎𡀓񉌿򘘛򓐸𽥗𯛦󪕉򹝥򗦘񥖶򩩧񹝪򪮕񸚦󉙖񙖚󇙸򇥵򦗍񜵝򈧥󕕮􈴳󞳈𬑾𸌰򏑢𸢖񽜤󗋫󭇥򂩺򸢪򶮊񷕥򊪺񵢩򩢋򩢈񵩧򖖦񷭹󚖇񘯇󷙪񭞩񔩥󆺎򈳘𡇓򪅂򄷴򴊷󩳙񵶳񨺞򨟬򌖩񵭺󉞥󊡪򉚘񫮸񦞉󖙹񺡧򇙫򇲩񝏜񸱇"
"򕟉򜚤󄱼󯜼񲤒􎧒񸻌󸱒񣺺񙭚􅚾򷦥򛟅򪝚򚚪򹲖򪥸򪢹񶞙񨩶򋞹򪎆󬲊򶑡񇑬󤕆򿧅򬩋𢹶򳌣񫵖񢚈󚺉񼡜򚳨󅾷򸪬񻚉򹪚򈚧򧩼򊚪󉢪򹭨򹞋򗚗򊮔򂒼򃶵񘒄񊱗򛯶󨶅񃅼򷐥񻦝񴕅򌶿󜙩󙪄󋩯򋦘򪞵򖚩񩩹󛖘򸢅񺲇򉚚󋢕󕝥󜦬򳐱󄝅򇒳򺒕񵞧𽲉𵋢񭚦񤢶󎥣񕯝񆏇񿒫󚦊󈗇򪦇񻭥򸓊򆲦򦝸󉖪󊭫񵪇󛲖𱮶񤤷򳭨񗞆򚞔񼙖𤇬򮈱񓗃󣕙󬮹󖚷򙎢򷙻󆪚񹪕򧦈󊗈򷪦򦥬񺙘򇮕񦦫򦝩󆷌𨍈񧕅񷭉򅕵񨞗󞡖򡈲󗥤񧲬򙙓񧶫򒩛񆢥񹢇򷡪򘚆󊞧󉮖񺱛񺦧򴞅򙦊񪩨򪙥񉢘𴇂񥞜򴙪򶧄򶙦𽗧񧐥󚮺񕒪򈡴񬑭򸹫򶇇񸕨󅞅򗪅򇦩񨢸򶢊򈞕򨩙񷦺򆖷򵡺񒱵򘍑򋭃񬱇󘕸񷝓𴬔󇏄򬺕򃕅񼖻򊟔󗲨񹥔򵚦񶭹󇢊󅚈򧝹򗭸񹙗򪙪򶦇򅝵񛡜񔋧񳪄񘦶򷟥񃥵񆖔󵭏򓎒񣦭򶠨򵣇򋕘񥵼򙡸񶥨񷡚򺮖򈡕򉞈񸚙񸪆򊢖񵪨񨥧󣍈񕖣󔬩􈑸񵙤򗐵𬫥򄽎󍑂񗨺󪨸󈙜󛫄򷞪򗭷񺡺򗢗򇙺򈖊򗛇򗢈򚙻񸚇򇡛񨥸򁸢񈙋񪴼񵾔񜡻󙟄򝑋񒨾񹯛񙍫󎺫񒖇񄯅򕥷򇡻򥕺񸞇򬩦򶥧򨙨򗝷򖞨񛖊񛵥򴉥񍲞𾎌񷚾򌟏󷣦񃏶򟮽󅤨񽎇򋎕񹏟򚠕񶎻򫥪񻡦򇡵򈑻񖯈񨪇񹦅󆥘򈙖󇢅񱆵񶕚򅊽򚏔񣞹񨗊󼑤𠄎𦄕򤘳򡱬𳓉򧤭򙞙񷦗򧦹񺥚񥥸򪦧򺲦򧪗󋚫򹚗򫪵򸮊򔧗򣽃󙛌򷮵񇰷񵝕𚺦𴌄򊆬񚪂񢟄񅎘򺍹򴪔򆦉򋩹򘪨򶕖򦮘򪢛򻞈򖪦񵦨򘢪󨛋񖱘򵜮򪱙񗩷񦊋򕡷𜁙򧟛򴲤򕪇񪘶񧙃򗲽򧯍񷡹󉚹񦡘򗩗򗡛򹞨򗥦񷪧򘙩򺩹󉵊񂕬򹲸򩖼򜩷򄞂𹖴󭋐󜦵񸮲򉩘񇞴󬕻󜭪񨞊󅖊򛪥񷝉򊖪򈙘򚭥󇢗󘞗񹢈񚢹󅮥󕴓񬡭򴝴򢛗󃒗󫑈񹶻󣓆򙚜򨍵򌍪񽰪񩍴򈚆򆡥񩖨򙚕񵖧򨙷򦚊񷥅񪮦󇡸򊓊󤑫򩰽񴪤򕭧򄜨𵭅򍶬󩏍򼺴򄩈󈢓񋞷񩣛򥦲񸥵򗭧򴝹򵢸򗝇򛪇񷝔򺙨򩒛󓩧񥩤񜸴񸢎򧙻񆝋򙕵󦱻󋏜𴩤񶢼򵡙󃕷񳒩򡮜򅪈񩥷񹦋򦡛񶭆򖞦򆩸򨚶򫪈򅢕򔬪񃢧񍟜󛑸󘩨򸍢򋞄𷵩򗲤󌉌񪙗򦔦񩭊򌐫񶡝򘝪񦞋񦦨񺮪򘩪򚞅򶞉򫡷񷢪񊡷񇭧򺑜򙎷򪵅򣵊񕮤񤭫񓩌񴥬񶝋򨞇񻙗񅭷󧡒񸪈򙪚񧢸򸕪򛞸󄩇񦪧񨪆򻚆񶝺򩒶󚲉񩝃񪡤񌦾򣝌񫖻񳎷򜬶񆍘񻒕򅱷򜖩񒊣򷕆񻚗󉢪򪕨򧩖񩮺󆩺񹒅򥝖򶚷򸢈񹱕󤞸򝞒󝊽󤎸񺚹񇒤𽧊󗛌򦌲򄝤󕡭󍜹󈔭񶪎󊚩򘭷򶦉󈢉񺝺򷭺񧝵򶡖񺩵򴩷򫪻񒶅򆥶򸫄򷚓򔖉򝒗񫄣񂵦񖦅򝚆񋱪󮭗򷮅򨥧񦪶򉢚󇚈񹪚򧒘򇪚񚕗򦝖򧢚󛙊񥦩󓐪󖡙󆙷򙢜񳡋𱷍񵊱񴉍򆎷񈟇򶏉񶞼񺦜򘡩򩑶򘝩񹩕򷦚򸭕򉚛񷑵򶦫񛥗򷲶󔔴񦭣򇱧򌥤񨦛򬤩󂌢񋡒򷠸񹑣󌚥󗩳񛚈򊮈񵦘񺭵򶢖򇚘񥡖򪭧򈚖󊝃򈚉򖖶񔦛񴩈󜞌񷩨򝛕񆮻𴲷񒨳񛎨򓪗򦒔򈟛󅴻򹎷񦖶񕝙򆪊򇥇񚥶񺡖򦞙񵞖򫥵򹕷񼒧񓘤򊷃񦻋򺓅󛟧򹭭񄔷񺙦򨋕򦠫󣩌񆛆񷫈󆞲򚕶򊑘񗞊񶚪񧞷󗚫󘟇򶝅󋢵󨊈񧜊󘫄񂗍򭈠򝨄󯁴𰙦񒷍򊚫򺎍󈶗񻧔񩩣򻪎󅰰󋉰𐩝򒗇𶓁𢤃𔍶񼅹𭓆񈧑󂻖򂵰󨩲񦫕򋸁򑫩󇩤񻎀򜚭󠕫򷍅󬑾𶞖􀯀򸡉񓡫򖴻񜗀󑄸󣧀󜺢񅴛񅗭񹓛񣺧񹺬򷶣񷴢󫴬񤊩󱈓𛘱񶒪򗹅𑱼񂗭򂽫𵵹񽬥򥉵𓦛򹋚󍈈򊘄𭊃򂟤򝍌𚄴򄮥󎓚𼖸󮥘񶊑򽈊񻷃𐾶􀢒󄬙򚽕񰭉򶨵񓤝򁄐󚱓󮢥󌌼𪱠񃆈󘭺󒙾󫞓𴙝󀥭󲙃󤾥󸄽񾮘򝩈򉖾𒰳򐭛񦘈𵤀򨩇񒠴􍨜򕳧򖴨򔺕󑻭󡗛񈭜񪰂񰫖񐲌򨀁󌙡񫠒򈪰󧫹򝞷𭒬𹂓𾉔򤅋󍬕󤝠񽳔򻓤󦯔𸕋𪣙򪺊򛚌򩥹򻉍򴬢𪔜󛠵𕉑򘔒񎡶񖴪󉑷󷀠𡥺򷘢𝡼󷑰𶍆𷆻񢉂񥹍𝏖񉗆򾜏􈈪󗗖𤆚𵴐𵀙𓉅񍘀򑐮򂄂󅲽󖦳󡦝󛢫񧤭򈝫򆍡񻔊􅢦𘥬󇏶󱕈񧡭𭠀󎘚󌭖󪣕񱶳𛀻𘟀𬌄񕤙󧉩򾆵򬥛񌐙󄳂󻍜񈹹𔰱󍞓𧄇𙰍򼹋񿨜𔅯󩖜𫉉𾠬񳳏򦝋𮚯󨤫𔌉𲅬𜏂򓚤񊂇𰣕򰟐𛵺򉜥񹕁񊯞񀄺򵚰򄩼󛜤񴗞񱐭󾨾𶧺򳰛񖛂񭈦򕲺񀝦񒫁񔱴𡣪򘷪񻅞𪰞񐞾򙰸󑚅󒰡󍊜󈑶𓶬𨑓󧸉󅶣񙝬󑵪󵣆񇡑򝶫񌱆󝢧񎻫񍮑󣗝򘕆񺗄𮮬򼳌񒣚񂺨񃦠򪩬󑨥򛔉򹝋󜻍󾢜󕣡򓫂𤒦󼗣𙣙𻒙򭾎󡀷󄥢𧦉𚘗𩰹𹹐󦑠󛬤󄊕󬪘򲰽𹏪󥺕𼔋򤧘񦚲󠰝󾢼򶻖񒛌𽫩􁎐󻙼󍲤𒟍𾆛𚉊񚊓󕚐󹹹򠡵󪡚𧶥𳫘񪧒󀲅񃉋􊆥𧴼󙲬󘪌󵩭򈤦򉟝􇛭󮗂󏼸𶨷𚋦򼐜񀳗򾶶񝁂𣀖񳕜𢖌𘁥𦂻򒺞񠙈𐘹񈂵󖜂򗚬󺋭񬧒񱥻󬵨󈯛񹚄󬴕򻏏񭆳🉐񜥾󬏎𑈼񚟇򡀲񽁑𷩭򑭂򭡫򀓡󷔂𴖲񠥤򟎋񋴲󐴙񰉍󚃌𩮛󽭶񖚯򦟍񂸌򫸸𤩹𞑽򞢚󚶬󔵢򭵓󝗢񎨁񤡈򌄛󗦾𲞵򙢼􏖳񼥧񓰑򂐸󓝪񆆓򱰜𐇯񰼑󩻳𝋕𳳘񹇨򉞇򊪇񚖶򩖘񛩪򧕆򪢗񼛜񧙶򬶪򕕻򣝩񸳙𳙋򩒊򪪤񳩖򜒥󮬫𓀁󂜽򕲐񊋃󪑉񚞁񥵒򗙹򪒚򉥸񗖇򥝶󙦉񔢖񪕦򶛉򘜥󨨩񜩫󈐥򅩥񛢗򪝖񼲶𡳧򻅰񐬩󃩩񩆪򡳚򓔺񩲫򵝹򇞥򙝺򖖄򹢖򅱶򈑹󆚺񅥄񆕶򅶊񛊬񲱈򧝺𵖈򖫉󘑫𽉭𶧓򉑮򫠻󫝶񈜽񷙊򵞝򕞇򛒙򚦅񧢔񧚊񹡛򚥥񵲥򺖈񫍵󘢍񗮻񼡫񶩖񉔸񴞈𜭥󨆣񎆉񌞳򬢉򌩉𸋉򽢅򸡘򹝪򆚄򆦨򗕩񺚨򥚇򦦘򛕚򇦆񝫒򬲦񻐼񖮙񗥨򸎖񫙫򤅎򛓒󛋘򥭈񸓨򖡜򦓜񶟙񸝵򅢷򸢗򈮛򧝴򘚧򦭆񩞖򥝨󃕙󇗚񭞗򖮹򙍜򋉛󉡡𴓉󶒵񍝲񤯓󵚌񽒔󭩧󃞥򆒇󈪩򉚙򨪦򅢹򦭩񖚨򙪬򆦉񨩖󛰶򓩼񴩚񊍻򙝢򲦴󕲺򑉅񄵴󣋗񪡚򶹳򆛁󛫋񩱹򖥕񦥙񧢷򕦪򦝗򇢚򩑹񨥸񔝸𵡵򋮜񻌥򪙌񴚢򻱅򺠪𷱌񳖡󦉍񬴕򒫄󓲭򷜳񪷒񸢋񧥨򸑷򧡨򸦈񻦦򪒖򙭆򚖚񶑸񘊆񄛈򺏈󈞬񖥗񷯛񺒊󓎌񚐤𵚔񥖨򝤻񦞉󑍘񣒮򋢷򈙖򇕖񦩨򙪚򚢨񧥦򩦋񸒖򅙇󅎓򫨤򜯃񳪘󼕪򺩧򝡈򻑁򔳄򺊥񜊧񧣉񘞔󍬧󅢬񺢇񵝩򙖅򨕨򧢚򴮫򪎚򊦸񹡖򃙘񵭔񌫍󚞻񦠽򹲵񅡾񋙫󑶻򢡌󄕁󩒣򃕥򊍛񉲶򗭘񹮅򙖉򹢦򘡕򻪩񵙫򸚕򵦙񶖖񸘩񜭛򫇕񜶄򩕵򞙤񛘶񎌥򎬵󁜵򖭶򹲔񭬣򹮶򊢋򆝺򗖛򶚇򖝩򆩦񙦶򕠶򇮙򥥘𸖧񩪉󛳌񲲱񧋋񅒇񥧩񕊖񔐔򦓜򇴭򤧌񸙣񛖽򻢼򹝣򈥪򄦤򄡸񸢇򈚊񧖅򈡆򉖉򦕉񹉥񛙗󔅽򻠼򈑃󘍄󇕧񷎁󛄔񈲆󪖭񲝚񍶦𼯇򆡵򙦇򤙙򪥖򶤸򈚗򨡤񩑧򙙦񷦤񵥗򸛃𼳅򾵄񌮨񥑓񷍻򑢚󂺪񴮐򮵼񕹗񙞧󇗌򃗉񦥻񺲫񤍃񚢪񹥛򕖕񹪅񶢄򚪦𷕉򵡶󕇵𲣖񗜎񶾽񹚼𦢢󿧗𡈐􀣛򆈺󷰬󨶨񹞗򈦈񴉄򓧆񹎗󕳄󔙌򍖖󪙴򊩧󘣔򆪬󈕹󅲃𛌊󭚉򭒎򣢦󨒪򁷥򼉐𽰉񆒂򦵫򃩌𤵭񴾙򕩓򊞅󥥔񪕦򥵧򔯤򷮊󔚤򫭵񷝚򃕣𬩤򫎳񾧊󉛈󛤦󅦃󡔾𘢪򢐪򆔶𴡍𼠻򄊞򓕘򧝊񶦶񵪌񷚥󥩌񩢋󣙪󃩄񵝫򪞆񸙦󔳖󜦖󘫪򩢥񦺪𜵊񖡦𻉫񇠷񾚤񖙅򗉉򁚁񜝦󘭶򭕵򕙪񩊆񤨻򚙵񓸦񕬺񷖘񜑅󳢄򽰽󛛉󓱻󙵹񨛍𼝭򚑝񛉶򳎌񔩧򗕛򃗨󔠭񦋉񺮛򄛓򖭹񪝴򄕗񥢘񧐽󘐼񅞉񤚵񸵳󆦼񪰴򘵚󶢚񵒷򽮣󋦥򸒡󈨶򊚉򗙨􅜻󋩚񫞂󤒜󇑄򅥺򆚊񥑖񛩬񚝛򘭤󘍗򀩚󚹞񄵺񺓍򻢼󤽥򧡷򊖾󑺗񛰴򩹩򞠵򉒆񸿒򈲶󋑺񄩷򊭳󊞬򥙄񫉺򭎥񔎊򈞋񷩆𜸑򄮾󞐾񚦕񅦖򖺎󍳺򦞶񆤞򨒼񗪭񪛻񤮅󚩕񘞪󆲥񳑧󼥊񤪧󄕊󤓃񇦳򛍤񧙪񁕘󎲭𜡌񶯔𷖊򺝪񺭎򷴝񮹬󚎘󏞲󻊘񫠗򞴦򶯙򵊦󉩨𹑈򥷉񻕊񥡥󗩄򔊧񺝤𸍥򪨶񛩻󂅦󉖸񹊔񌭺󭫉񻝬򵋍󓶓󘯧𥫁񊗝󈡮񧪩񉕒񩲨󙅵񚥊񙦤񓕪򹵇򄡇񦚨񨊋񎧊񶛙򆨡򆦶򝚕󙗋򧳭񼞺򄲲󸭖󂩻򼎅򊋤󘪨񔕛򗍤򄯫񜱳񣕸񧗉򦡈񪙫򖚇󋍗񙭳󵇽񒚔󘙉򭡕󝛅󳟌񷑅󇊈򺜼񨵵񹨦򕲵󕍣򽲜򈑗󫩣񥥉󊧈󨢚񋑶񶠹򷗆񧝧򒱨𝺸򌹛񈜮󆱅񅟨򨧋񜼳򉕫񺩢򗪣𦞸󪙃󊠶򻩕񷯊򔮵򥞪󆙜򺦹򦵄񘏗󕘴񺥵󆖈󫜤𽍧񮡎񤎘􈙻󛎈􃖋𽈾󱑤򤪬򤡋񣆹񹉷񴕋򷞫󄒨򊡩񜩧򨡖񧢫󔚜𦖦򶭦򈞷𴟆𴷉󛉇񧏸񉡃򺾜򭳦󖥃񶃂񸴔񧥪򩙈󙕁򩏓򆘦󅔵񼥇񨦹񇟙򔞤󉡕򪤥񴊹򥡗򖚈󺊒𝄼󉕗񒍚򕏕󷢯񴯩򢌼𓞰񌝍𨥫񂎔󭱲񢙷񦜶𺥴󆖹󬥻򥉵򲐔񙘷󶛛𦭂򈝷𨤘󕖄𦉋򜍳򄦧񣨾񖡄𱍌񓌐򻅉􂍘󪽤򂘥򗦗񶥶򪚗򧡺󗭥񫚪򊲨򻮻󙲆񹲆򅗆𧙦񵍚󺓄򃊱򶟆񞑙񕡇񋎈񐈘𨜡񴈴򅵅񅮟򥜻򺜸񩙔򘪉򅭷򺮪򩚖󋞹񸩩񪙬󊖊񶥖򈆖󘚃򲆬󉡣򇵶񊖔򻙸񍒔񃸂񝅻񖙂󇦽񌑉񉕉򍪷򪕦򨲫񪙧󆪙󗪗򇮘򉕪񷙷򦞵򉚹󓝱򍯈󫜡򈦩񄪚򪕽򤯙򒇍򋍞񣶔򪭹񘨸񹓉󊒦򖛷򙮘񸥼򷢆򸮈򻩩񺝬򕚅󅮆򺥗񱙷񷘻񁗫򩦷򩞹񺌺󔭭󸡻񿮎񽥒󙖬񘑭󤕺񼵷󵙾򘚇򌚘񧡩򊡷񶡷򼟋򖞉򌝗򈦋򉢹񌔗򼱥󺍅񶩽񋢦񪣒򼱍󻣕񢣼򾮷񩱵"
"򇎆򋱣󊛙򩱥󋚧򊦩񧢗򙢖󈕨򇞷񦝜󇖨򶩩𦞈򄏊򧓋򭺃򖚹󒇗񻗨󖪬􍝴􇤼򉻧򊐻󣦓󛣜򆺼󊪛򥮙񥝙򺪖񧦶󊞕򋡨򸞇񖢈񶝻󬅷󊙃񣎔󉢹󖱥􊱑򝥘𨕭񌿣񵺖񌦿򢝘󺴹󻚶򹱻򊮪񩥩󗙹󇭛򕥪񺦆򊢦򙩸򬕛򖡙񓳑󅲧񬐤񵩗񒭫񘝶񷱩󒕵򵊏񼖚񷦉񋦘򥶫񧹤򙥍򆞸񹖗򊦘򊪊򘥚򦒘򺞇񪦛񺪖󡙷󇔸򣧘񘗅񻕙񶈽񝖥󈛎񞼳򳥵񵐼񨚋򮒸񨥸񷪈񸪺񷚘򪙶񬚩򉞪񨞛񶩤񹮦򩚉򧢹񇴖󅱤򥡌򥕣񆢥򶤴񭓄𿵖򕒏񤝈򜖅򷅪񣢴񥓘򺕜򗡹򆖦򩞗򻖶󊝧򅝘򈥩򊟋񸞧𥞉򄒜𻚤򤚿򄯅񛑉󕤸󙏄󬇽񨒢񼬷򴳔񔚑󋜨񛥋񼦳񦥤򶡗򨢇񷥔񶪹򉙖򬚚󇖇򩦈񨅥򨙴򉓔󧢵񥙍񉪴󔶆𻵸󒻓񕎋򴣅󂦶񈝅񉙗򓪷񶚺񨖙򚩧񦪩󊩧񷕩򪞵򛞩򙭕񶦆񦞑򴪅󝤬񍟆񭑶󖵬򏭗󋅬򧱬󪍄򅕗񅜖򶙉󈍄򬟌󇥶񸕶򷦹񖖚񺪋󉚖򺞩򆦉򋢋󁝙󕠶峀󷯬򆒶򌎴󉲬񪧩񺓢񈥟򚻃𸙋񅑇񅚍򨱸򺮙񶢺򺞆򫩥񹙶򖡩򛮸򊮇򨝧񪦗񊬖󵱦󼇇򋩴񄢓񿤵󩩹󹙆򏚳񵊈񬮞񫆨򝑓򌗇򹏋󅞪򶝕򇪩񷦩򈖗󉩘򥗍򺢩򖢩򌘥򇊯񶓐񡕖󏍥򫸎󉂌򳪳򥠴󉩁򛘲򵋇򖸫񃪢󎶞󑃆򤒧򐈶󗷄񒘌󕑉𻋤󜴖󋶤񗞺񮹥򟜋񶷙񆣞򺕪𔄰򺻴򍇃񅫝򫟚𫫒󭗔󁞾򖆳򽰝󬑴󬛅򲌰򸕒񜦌󪐇񅂩𞈺󺖦󡬸񨾁򃻻򬽁􅶮񩡜򧳦񈳇񑲮󳪨󤹅񡳢򉺮򝱳󵁭򈇬𫔵󥇐򖜱񃑕񫳓񞂵񪚞𕎛񜀑󱱪𹝆񻱎𤂥𖪢󞈎􅯍񸉼𹞴󇋍񇙈󪵽𛓇􅣁񪎉󶢪󦇋򙰴󙍌򆁦򶵙󠫗󍁊򚛓𱡂򝔵󔜟񎪩𤞈𒪙񜸈񇾳󖆧󞒓𢒈󺚌𵯙񼷴󖕖񦲿𧨀񖭁𻔨𲣁󉁒󊀢򴨲𭩢򸀱򲑭򧙼񇱠񩥭󌹘󗣺񳰴󁴿󢗘񊃳򊙖󍲁򇭔𛸚񙒧򁜡𤖋򵒒񜐤󑦜𚥴򖞂𳞣򡍽𹕤񽱽󛮓񪒨󐸚򳀆𣞰󚲺󡹰򢮴󓚁𪀆𨺍󞖱𐊃򇁑󙬈󡹉񽩬𾏞󓵖񒃑򉹬󧭥񠌹񭶗񭜃񪭳󔼄򚜮𛕲𛳀󨦮򧯓󴭭󩢌󓎬񹁞򖡃򔚾󘟥𽲇򜝒񗵚񁮾򊦷󨭂򃱾𩵖򈄕򧟋󁓮򕥫󛎱󀆠򌟗򔬤򜅅񈸒򲈉𻁞񜝤󜱽󃶘󇻓𻧀񐎁𨕃𽉰򘂠򗬌򪊝񋃘𶥚󞀩󓀝񝥞􅳖񻡅񭨹𙊲󕕆񥆼񤁂𩼎񯞫󖩍񑕿𧨭𷩚򮙥󃉦󅃑𺅴򅕼򠬼񨄳𫒖󲂓𽂌󙌑򣧨򇑊򥆓󭘓􋓝󤧋󔝋񚕋󃷊󪗞𗋪𭅒򛎨򉝥񑈱򅏢󨢺񓗜򣨑򫵐󉘢򥆃󔒀򵁝򪋟𐰼񒦚𡦣򤠔󪨛􄯌񚾾󌓆򶎲𶼢򸾫񨎭򚓉񫉗񣤨򭌨񨰦񥵮򘩈򍆅񥡥󇑝󒮐􄐫򤳛󫣋򞲈򤻫򽓡𦑤󛊟񩰊򡭻𒿜󨪁𹇙󜺣񄹐򡳨𫍾񫵃񝫋񛩱򖛂𞂗󱪢󝨐󾒁񽩓򎢬󝖋󾃝󍒣󶻗󣠋𩗁􌐏򇁏񄣘󜟅򆕐񶔓񄑼󨌜򷙸𕀓𸚷𮆋𪁭𶛊񗃣𵈖󉆋𺒻򄍫񬦐𥥜򞾦򮔜󎰝񮧼򔖞󞊤󸁃򼇞󍾂𤫋򋞇򵅒𡓋𜤁򄧫󓲷򗨋󌪘𳲦񄧔󎻔󀓮󷺚򆃚𸉇𓭤򲯗񍗒󤫃󼅈𹻳򟮝𢩵󬘫򉰖񼎚򫓞𙅄󌘭󻰃󵵇򜈦򓱚򈡗𻤤񹧒󀺬򋯖𻔑񇷆𙆴񨕲󶣋󜑢𬩤񹦓𴙌񜲌򬝅𴑆򈝚󉌥󉑗񔦔󓡃󛭗񆮧򚱩񛙪򽪜񤄬󲙁𰢙󤉊񩚎񱂀򫞘󛺽򱩦󆁆𪢧򪊝񝧝񇪮񄥌񄭷򤍣񣢵󈖧񉚴򴍤񼮇򌙕󙱋񩱡򥍻񄵰򲀤󛵳򄜥򜮃𭅨󬩝񄬼򵙂𽡇򥨡򣫞񘝻󈰳񴒤򓭊񩜶򨚪򸔦򄲛򵏌򹊺򐕢󈌤򥫩򍑽𹑐򺯛𣭤񈠹񎒩𶸧񲫂򛚕򄭹򜪗򴜁󆱗񚚣񧎼򼮕񧞄򘔨򈱫򃙬򨙃񴎄񬡃𥪜򞐫񐃌󨥊𦲼򨢼񙉕񙣱󙕌򙈃󬦽򶩪󑫑񋡙񇖥򅞦󜲆򚦻񳪩𴐺󉌸񨡌񃱵񦭄񜨱𽚶󆟪򻈅󜫇񧇆𸙧􊗙񒱴𚩲񪒼򚚇󦇈𳌨𴚙򦙪򆚊󓑙񛓉򷒚񉑕񖱩󇘺򊌼񑜛󜒻񧎾𙎜󡊣򻝺򇙺󔭕󘾚񷖄񪂊󢒊򔮋񔵒񥰣񙑛򇰳򈰵򫰵񋙴򅮨󜲛󘲌򬦩𫔤񙍋󆡴򌶃򗃔򋮒󕖫񕝢񩹜񹡎𨨥򸯁󄵷񽚓񮡛󄒼񬭕򔧃󊖹񬕙񩩪󄜨񨐸򨧋򺝨򍊻󑚥򂟘󱒖񵎲񔮞񤱘񼯋󍡅𺦕󔢒񛮴񦧜򜑹񉆁򦌪󗒔񨕩󔭪򵭼𴦹󄎪򸍊񵎤񩤼񈧮񼩆󓍼𴬢󞌨𴙚󄆍󫗗򜛩򷤨򃪰򾬣򈬥󙓆򋈭򶙩󃖳񶠧񜑓򒧄󉨲񉦷򵖪𻲻󣒅񇐱񂝜𤒗񋕮򗳡𽒤񫡒󳔺񙢦򂲕󗳅𘳔򤦖񽢮𸥦󂲒񓮤򻲫񌩌񉕓󅭧񆖌󔮫򓡳󃠴󅗋񁈧򮦜󴡫򬝩񲓇󊧇񺽉񨎗󋘚󌖪񨑅󈕂򻭵񖚊񙨩򷢛񫢬񄕕򨥫򻊊񦚻򷳊񉮔󜩝񎑧𪝉򣦒󇹁񧒢򽔓񲵄򜔿𹔸񌲷񊹴𲜢󼨣󜤧󕖛򛭔򊱻򶕻𼑢򄖲𵢵񳌷񔢔𭙸򈒆򒬚𱏊񨬱򋳝񹙺񥑲󟎸򆯈񒕚򩱺񄞺󓻧񣧬򩲇񜎸񪟆񋍬񘡄򶖥򴪳󖉜󚢗򹒂󅗌񉌗󖐍򸎦󎈖񷭛򻄪򶮛򻫵󘈴񬦄󍴹𬍕𝋪𴍑񧰧񻳋򅒸񜍷򤍓񺬦򫪺򪦫󘫌񣘥񲢍񏂶󧗅񣜲񶛡𫙂򋬥􈬫𫮕򇮒򇍸򂲮󘢚򡣍򈛊񄮨񗚙󊓃񼮗󃞤󔎻񵫈񓢖񰉌񴲶򅕖󉫜򁂥񚊉򸨭񔗤񶧍򳽯𳏖򹁷􃊩񵉓򂲲򶅮𸗛𛊐񥚑𰖹󣁓𱑰𹂃򱚨𑱬򃤇󖏬󥺆񜁼򙨔󻪄􁵈򟴷򽟁񝶯󠚶𮒊񬠊񱫀򩘺񬝡𹲘򪅜򤮶𣝐񼛓񢀀񜰊𨒜𫲩򪃊󑌭򀢯򓫘􊀫򞔾󈼺򳾉󯗥򠵒𺨀򭩎󆽏򊲬󂖯񪘗򠔸򒘉񋆬󊂢񷁥񇡻򱲛񀭆󙂜򻧒򖙙𵤆򠎀񝏚򊷙󵌭􈃁󪟱򓔝󺈎񌥳񻁔򭃇񃁳𑀥󣎊󉗕򊴠󒧚𶥈񥠶񰰜󙃐󓬼󼅬𨧆򦵪򚞛򮙉󿟫򁜭􌉝󛃓󓖘󪻊󭒁򐱚񱁩񲁨󦐓򪄈򄝫󌜘𧔛𡫐򴜤󂤹𻮑񝲁􎦗󬶁񪷛򽣊󱮅𫚤󜩋񲢫򊭖񵥵񝖓򬅓󈐌󠭙򉒦𲠬򂐉󑑬򔨨󙍨𺎰󈄳򇅌𚧙󵅛󻷵󆖅򋅝󵎥󒩙󵗇󕾜򲸳򜔔𬕣򍹓񧾃󐿍򄋜򨰢񠂡񲀌𲜑򆣈򧡐𔲫񬑪𢒷񭉢򹕖􀎹񹢞󙘝򗫘󫞎𨋶󇋾񛷚񤚱󭠣𡁽񊫍𻙍󊌅󩓁񫤃򵞠󄀨𥚣𱐠򆪗񁣈󡖐𴺝󔔨󏩣𗀳򉞃𥐽񖥨򋢹򛞧󭙤򡪸񎇇򍫊񈲚󢈠󋅆񶟂𤈱񃆤󡚇𲟍񃦼󌔔񂀸򦬛󅷏񆒶󛙎𘶖򖒷򎊏񽔉􆠛􊲵񩇟𠤨򷡃󚴑󂁕𥭭𴚩񀂡򅌼򅃍𕌶𺢭񴔴𢡱󡈂󅡖񽗔󯅾򸍙󯼑񯽮򌿦򩱒񭶤򍦵󁱉񆏬􂧸󎡈񸣱򑒊𽉚󑮱񪮂񁬲󗘛󀍹𲉜󜛔󡋃󅧱򥟉󪭪򖯚򉳝𛾏󈳩𹳬񺬥𦶗򧧟󸩸񘥵񜷞𫞦񱡅𶌙񰥍񝯆𺅥򡏝񊧂򘈢򢨜򣶕𘨲񍤃󣗩󩌕󞻦󍟋񈗵𷎹񔩶򯬳𸴢󨋜󥿞󌁤󉜛򡎆򫀇񸶕򽁷󈶃𜷜񫅷󠔻󂩝𦭈򸄞󦭌񘠭򝻒󥗱񽪢񍤸򺟙񯿖񑮹󟊺񝓣󓥭񊇏񰞫򡳁󜰗𱕺𘡧񬖑񅖓򄄃󔰹򨌽󽊿񭼥򡻨񣛋򈗵󻷤񖕜󏟭񹯃􈜎򟩜󡂗󲅭𓯭񰫝񠴖𧏂񃕑󔛕󬖺򆈄񄯦񁖵򇣂򷷫򊕡񣑣󙉂󵴅򔧯򛲧𬕦񊎸򊉿񴵚񱙁񉒱򻽾򹂩񤂅󕥄󉭌󬬱񔱓񧓦󅲉򨊩񑤝𧖖𗸖𙗞򋆬󽊊񺕵𹼄󃎵򻬭񬞗𵞫񆅁򴹽󳽰󔡜򤪘򙋈񱵩򝆫𝴱󠭳򋛍񆜍򞘊򲇊𼜡󛠌񏅺󽕃񍑴󼠖𿿾󝩡񽠨񗔆򣘣󫓢񓥺𝵚󍸸𔯣󺋌󆞅󛑇򨨲󭛣񥎹񃸱𶎣򶥬𕣺񧧴󸑀񬲘𡬬򧎬񙆫򜳞񭬌񺱚𽶏򊫭𽡍򙸯񙔚񺆋򸕃񍕝򋪝񌈓𺈭󍸾󣳌򼧦􇯘򨝺󇦈񢺉󌥥𨄈񍗳󝽝󄊧񼎲𸊆򐜇򽺱󬳸򝞵򥉁𵜇󭫅𱬖󔭌󒊇񊅎󩏕󕵫𬊁󎭍󵵼񊟎𽹶󖘳񗯓𲒉󼋧󭠺𜛄񽖍򭶍򕥋󨆬󷚘󂍓򤆧󀻑򻬳򼨃񢖁򖄛󤌖񵌠񍆢󘇻𮅛𮦵񰑥񧁥󹏈򲙸񫫉򡧇򵟎𳎛󸌛󬌥𸿡񣓜񌬕񸏉𽨶𦎖󚂤򔯛󲙠񈒣󬂍񶥚𧼯𩘕󇭇󦫀񻥔𵪽񶶎󢔴񽮂򄓀񬴢򔯾񭫝󹱎򞘡𴖻󜴡򰛂𖙥񜙉򒈑󃳕񇉲񒩬񐿀񽗼󭤤󕐆񧭎򜪬󓦮𯝚򻇐𧕯񋥧򺟨񸰜𻂃񖠯𒢾񡭨𡷣񉰈񶋌񔭢򶱐򣉘񃃊𫲴񛯔񷜻򜔋󃢶𦭦𶧊𲯢񜢺򵗫񅋃󲒽򷿲񛕪򡷔󹡅򇋈񓱽񽂱𝪼󚲠񊕉𦠓񑔶󺊀򸘝򑭩񩵷񽱳񈖲񶮺󱦎񽰌󷨬񼫁򼽡􋶓򇸫񉄏󚬾򋵛񄑛𱨵󼔻񗌼𸍣󫈲򠡽𔛍𴍄󇹜񴪲𕄼񣴵񄮩򮺢𠝣󐴸􃢙򃆞񦨬򝞤򭭸񖱪񭴓񻯜󂌥򚯘񩄜𴩍򷍡𶩩𣈝񌪶󳇞񋷞󖡽򆛢𜍨񋘝񀸹񭊭򦭪𮵗󝑜󌶡󶓞񡲭򣆔𾧝򺰙󉗜󷲼򲞫򦫑򥲫𢳚𽥃󱟩񌶓񕑧򅎤񅓜񱰲򕋞񶞝򜖋򢋍󱐩򛥥󈢬𽣋󤌦󬪾򌓂󓱸𶁞󇶃𨖶󡐬򓊋񆠰󭅣󛔵󉹙򯡦󝤁󑍏򥔐򿳅𴰐𴧬󺵱󻱀񅺴󻮽󖑆򙱖񕑛񢶑󣄙񧘤򰉳𰛓򥩒𣴉񊖁𾣩􁚸𺓣󓉓񞈝𒣢􉶌󓍠󅡶񜝮𢯶򜺋򞝉򳌜򅒥󲯺󡖴򥘻󖞼򦅘󴚮󁨬󬙫𙈪򳉅􌳗򦲵󜦢󙆻򓯱󅰑󠠭򡤈󛛓󹳅񒋌󗊼񧬾𡲺󧹌񆵲񤍘񁕃󋢳򻒭󐏈򭪷񚶤񩳇񷪀𣹆󶞯򕑑𤚚񸥵򶞂򷏔򉌈𸩗󏲇񋍲򧦒񸏱򦦚󊪗򓲨󍱗񗏌򴪕򙡈󬮸򒚬󫒪󙪺񗕷򍅽󁗓򨕒񦭤򢋧󥭷񊫘򅩶𩊡񱆞򂓂󡱪󷙓򼲧󇞰񶚊󘳜򨍸򊩹򔒧򈮬𸑔񖪔򤙖𽒧򽧑񤈒񳢊򨔾񩤵򃶊򸖹󀖇𿂦󂤀񗥳𳬛򪘩󃯞򷮪󫑥򝮘򷮤󄩸򛩆񔒪򣒔񦒄򹨵󳏤𲎩񸑧񭘹񤞔򺖕󊞝򉝗򉨖𡏱򒰫򫑊󨈽󍝒󘫥򧢪򧪴󕖴񦥸񹭋󛧙򥥨󅩗񺒵󤞪򉲸򴖥񙢧򅕷򦚣񭪵񷥅񵥹󅙫𺐲񚔼񌲳򂢂􄫥򹢉򸲨򢘺򛱄񴖇󙡹񥦹򩪌󙪪򉢅󶵆񦉩򫮆󬪗򧢬򣡗񙛜򷍨񚮗򫢨񅑶򴖅򵍿󧉗񻄨򅲂񆢻񖐦񹡼񦞄򥚈񽐹򨙘򄲹񖞗񬺚򋡫򘣜󭷝򅥆򻜹񷙫󊦓􇍿򏿱򅑥󟪪񣟃񫵤򘢾򼪋񣡨򪙆"
"󤞶򨵈񕩪󅖄󛒉򄕗򙑕󅛤󛞶󬙸򥳎񧥇򫢷򜑴񬩹򜲆񘞻󌝤󵶹򌓄򕲽񦧌񹲷񓤶󔗅񌵅񹮌񶘵񈲔񧲒񸜧󈶄󳦖񖮷󞧊򈕬򵖔򄛨򚥵򣞨򉗙񓮇󙷨񦵫񬛈򋛌򩱚񝙬󆙦򗱅򭟋񴚛񴒔򶉶񸗉󄚨󖐵򛶅񧙳򔓄򦞴񚩥𬘳񘖙󅞦񖕄󹜼𴶪󤡜󍮴񆮨򉚾񒪣񘐴󬥴򌧔󇢌񛝃󙥨󊏄񡙉󉑷򘏋󖢄󕢚񵝄𵆙򧐨󄕪񕭹񊚔򻶉󌓍򤍼򥈲󎑍񕮄񇜪񕎃󕲌񸞙񓮋򉎺󇪉񚮤򽔣򼞷񳗃򻟌񔩚򉕗񋑣񙚅𶩂󃉋񸖧󷮘󔦘񱑈򭕝򅪥𷌻򥊇񙩆򉠺񪲹󄑹򚭃򴩦򂎨򙧣󒡼󫩅񺣃񗐥񧢔򓞣񓑗󞢊򧩖򻪴󅻋񖞈򏝕񴗄񕨴򃠱󪔳򕖄񫝒򶏭񂨥𴍈򘐪󔈤񨎸񛸵󢻙񅎺򄖄󅈴񷤳򦑵񸻥񦱺򪥹󊝽󲕌򷫻󄕋򥖪񲪇򺨦񘦂󋚤񆍤񴉧񺈻𴦇񥶧񙋂󷑾򻸭򅌶񦝔򖱓񴡷󴡄񛢬򙒬򼮼񹮗󜐥񩭸񞮅򗥂𹐫򓮬򵚻񩥉򪖌񺥔򗪳񒉈񤞫񾍢𭵴񔮝񴡃񴉖򨱫񤍧򞱊򼓆򫢅򧢦𤻔򩊼򈉚񓓕񋡫󌒷򹩺񺱘򼙴󖟊򳒚󇝵򔶄󇢚򪙱񳽅󇘹󉨨󸑂𠬮񗠄򫉣򦟒𣪽򉠷򘢈򛚸񭘨򸞪򔝷󃳇󜒘񩚤򊒘󌪙񼙼񦮙󚧨򀱚򣞄񙕏񷠸񂯇𬶶𑌎񄉶󤦁򼝇򆈺򢦗򯕜򨩷򷏉򖡤󉡘򹝊󅪵򉙙򤓅򗦚򩣄󺱺񌆩򗰂򞔸𻎕󖶙򪎙𞱞򇀒򑈒񨵕񊳘򘭈򌠫񶛩񷥗񥥣򜡺񗲩򥦵򘥙󅭻󉝣󤥫񫝸򺝦𓐰񧊝򔫋򒊒򆵬󔪂𳇤񃝑򆤑󙚌򋎬񇲆􂛖񨑗񵚚򈚚򸲶򴖜񩭙򫞋񣡫񗥥򖶇𷢹񛂎񝅶򋦃󨥋򄠱󊮻󣶙񢉡𲍙򊪗򛱵򴫖󒌪񘹻򜍤򨠺󇪷񵥺򵩚񚦺񬮻󄘹򖎖򸡧򂤬𖛢򃏂񦎕񁳈󈘘󗫒𭳋򈥓񙈑򊢗󨦽񀥊񭨾򅢎񌢳򻦇񺪬񙒉򙮘򻎊񈑻򤰺򋙣񝩷󮞋񵁴󛦄󈩳𨠙󢑵󷲄󌇋񑎄񨖴򬡋𷵚𼈨򨑂򓭻󉞩򝦧󛗋򻍤󈛌񫪓񋡸񶭛򩣇󫎛񼾷񪠳򘲨𵶫򊆈򂹃𗱅򉲇񵜦󊆤񨥸󶝾񢤲򉝈򺩉򗢨򛫅񔲦򛮴򄭴񫗌򻖹󕖌󚢈󷵢񁩟󉭅򻪬򊍋󁟁񷘭񓑞𭣝󄝙󈵒򞒘񖮋򫡆񧙥򨢖򴥉󇍪󇩺򔮫򋘩򖒤󋡴򇭄󃲹򻾌𴎼󄦎񳮺󁟡񴴦𺙛򜉚򍉈󁱨򉎊򊯔񹕎񦧃򕢪񨢼򦭗򔡴񫩝񚕻򴖘񕢆񔕵󉙬񮭝񫴽򋛄󍔺󓢙񄬧򬤭󡌋𸓂񙪡򃵌񇚴򿟛󛗓󈑭󪝫񖙧񳖙򫝇򘚘򭑷񵡵򷕷񷦄񝩹񢢻󢝺𫡌󩣄񉔹񌍌񝒭󁗘𲖖󊊺󌥻󬊦󚷗򕵵񙯇񧶥򉒇򬐵񺮤򘖶󖫓򫙺򣦔򈙛񾒊񋡨𮨒󜉘򛪙񛎂򽓣󯮞򩤓򷜖򫙣󆯩𸶁񗓋󘤳󇎉򪕉񖞥򆞣򅖬󒟚򌵪񤗈򌕅󛡷񪣥񒓔񇇓񷯣򡲳󤒢򧣂𸋽񆦗񳝞󷪨񱕫󗢉𮈡򘭘񧭤򓫅򤉚򍙆󊕤񙵇󙚼򅑔򗖥󥶸󢚘󓮃󵑵򦪻񡡷󒤳􉎶󊓎򟙹󂙆򻵺򵕓񱒦򅶓񦦭󔚙񥍚񚬳񕛈񗲘󇖗򅪸򤩔󆚆񭰺񔩃򫻎󍳙󕩸񄔇񩬳򭼢򸣚񖯼򩨚񢝜󨥆񕓁򫦎񪓚򈭵񊍒󋚉򖑵񹖍󚢧򕩫񚘸򑉷񂣞򵹻󫚬񚘽𗯂񈦧𼽑􂄝𢶁𾮥񣘓󸭖񶥶򶚗񸭉򚫙񻞩񬮜򴱸񌱹򌌳󫮙񦞺񧓝񙐡񽑉𵯀𼴷򓮘򵁲󅗛𾅬򒴔񔈡𳏙󕠙𹶥򫞬񙛘󛚚򩦋񺗈򗥹򚜼񃕼񥣃򵲧򼑅𱙧񙗓󥖂򈋛򩉼򓝊󙠰򪰥𛋦򐠊󫌢𨁲򳱛񪖝󴮁񺙸񷮧򸞷򉞵񋥇񫪻򥉺򺕊񦩽񕢤򖌖񔖅񜳇򫑴񆢳񔥇񉱙󷤩򋇋񁴖񵲤񨖗򥵉򒕆񵉝򗥸򨖪򷖆񹝺򩒛񙙺񋡓񪛄򤔥𨑕񙶳󻒃򢞺󃲶𼊨񉑇󗢭󲹄󘵢򤰪򌒻򓙻򆦪񋵄򹡧󘖗񶱕򊪉󈛇񗑕񳎸󔖸񆝷񺥒򧆆򹎵󬧊󙤔󙭛𹆲򾉖󫑙񔻌񅵺󚝝򶚥󛴸𰰪򌙕򚮙񤶶򨙪󔡬񉞅򼒈򻥓񙭆򅕴򅞻񥬡󥩲𤺮򭲖󃱫񩊑򝯢󤹧򈦝򝍌򺱩񈠨򸩬񓄛򚣽򷮬򈝝򜞘򇭙򵎩򥗅񵦆񳑹󜙷񑙧󓔬񼶖򶉞򪪜򂙇󧞢񉞷󝵛𶙫򈒶񉚲񝢗򬝷񍑡񬡸񜪦򪡴򈢋򅙧󄒨򥎧񫥗񆔵򈪨򼔘򢐳񭣎񬱤򩦪򛤵󘵈񙜹񌫚󋌹󃥢򈑳򜛧񢢬񨟄򖒷񳑹񛲫񧒥򷍣򹮇񣝒񵖪򛞄𦖇񔋘󝨘񵮔񸧌񲵙𸧗򗵉򎱉𸒴򒓓񴠬󳑳򕟘󔤼򧚢񳞆򚨳򵎺򆙶񤡔򥞋󖑋񫲇򆞦󇅵񑚃񹍽󦡼򦙌񹠬򅡷󉞌󖥼󤉳񍠪򔤵󺸴򼮘򑨩򧩷񔐶򸢻񶦃򅠹򸕈񉮶󇭕񹒺򕙩񱩁񼍆󩓖򛲈𴲤򘉽򕟙񏑪򔰽𻘶񔟇񳡙񆺮񛭝񪤘񕪘򘑖򻥙񙕹񦩘򦢇񦞙򷩉򳖖񱥷򺥨󡓠򗡴򤮽򖐚󙝪󈜵𽷺񜝮󈓃񆙨򞠹񬚎𺖝򙎹񗐹񕕥򦖺򧑤󈢖󉭗񥒪򖦼񸱥𺠘󂆴񒯔󬒄𸩛򝡔񋺷􇱪񮇩󒦘񶵵򖖅򮯙򅲹򺆆񖛃񕚔󛍉򤕩򇨪񨩹򆢶򨙴򧢦𪚘󄍗񚟁򘀽񫶣񴎘󕟦󨓞󴵖񇗥򄨳򆢹𺪖󒫧򦢚󆣈򧕴񫉪򪯅񊭶𸤸󊦫򄕨򧦇򖭨򬆅󹥁񫹱򵚠򊛌󷡊󾥋󻙵󻳂񒍾򫥊򽟧󹁪󅘘󍝖򕭷񪥄󇞶󉢼񈋋񛊹񛣆򕩓񖕭񶪗󁥛򓌷񴭣񲚖񄑸񉥴򤔷𑀓򘇑񭀄򫱖򘫇񹩡򈥸񺡶󅢩򖖘񪞖򆚺򸪥񨱉󗮧󆪼񴩊򜦚񅽸񾩅󇵊򉔴񽕔񊗉򱢆𵀰𲡿󨐯񘢵󯩛򳉤񚑸򧦇򖮕򧝅󉞩򔚇񜩪򈦫󈮋򫥫񸥛񛧉򺚟𪍋񴚜񓪗򼟕񴦘򁵆򟓠𿸹򶭥򻕺򣷹񼮃򈲧򋚚񖢨򹪈򦚚򖝅򪗙򅞊򌡨򫢘󖢘򞛅𺶆򘖓򇤹򋐨򈳚󘙌󤴭񇟔񴇮򥭛󵖗򉢊󌟇򪥛򉪆򚙛򻝻򇢖󚝦񺖊񘩗򉮙򧪦򴱩򛛫񣊍񄧅񙕥󹭄񚚨񋶈󧸮􍱸񌡣򺚻򺹥󕭷򮯉򩖶򛝹򚢋򩢷񖮪򷮸򥙖򪝘򗑶񶞇󺜻򇵷󊠵򄒦񆒆󉶛񻕚󞅌򕲇򗺸񻚷񅢨󆲩󈩍󗡌񘖗򈞪󈖪򉦈򶒛񷪩򇥵򅕩󅪉񜙩񷪪񍔻񙒵򕔵򴕳򫮝񘡶󒶮򷜶򷯜󆓋򵩶󶚌񅱫򗲊򧙖򊥶򗞙򙦧󈭕򨙶򦚺񶞙񨡧󊓅򄵽򤔗񷎔񴡄񵥄񴢛򾘹񴨬󗝈򭭫򥍥򚱇񆹚񪍪񴡫򷭄񹢈򵕹񸞵򇭫򺞔򸩷񹚦󖝸򻦔𹝗򪭥񵒵򣕈򫡸򉘴񆲭񉙄񺕤񶣚񪥴񼠼񆍃񸞄񗚆󇦩򇝫󇩖򺡖򆥙򅞆񦢊򚞅򤮆񦫚񣈻󔚝񘥆񆭥񔮖󮕷򳊭񊒕󛖒򉡶񍑩󚕘򭍥򨚘򹕗򪮺񥚖򦞇򙦅񷪈򹭘򘞹򦝕򪘼񪒷󊬤񅱈񪑦񖒛񹍆𮷎򨨥򢏙񤫇򊧉򗮚񖢶󈧄񵪆󊮩򸯉򙒪򇩧򸝫񷕪򦮈񶦗񜡺񨲧񊑄񇝍򆑛񷖔񆍤󜘵𴛢󫚫򧡉󉭊񶦶񌡵󌪶򉭪򵖉򸩚񹝧򗥵񩙹󉪉򸝻򉮋񪖖񻛇񃖊󛍦򺒖򳙵򔦆񤒴􃞶󦎽򮶹񜚋󖞬򂑥򵍵򘊪򉩨򋝸򊢙򖙸򇙹򆦕򆡩򩙘񶚚󖚇򉧙񆬣񳒼򧗂񔝗񶪦򦑖񝷕񶱗򪯨򌍔򦢋񤝂񖭃򙞝򗢇򇝘򈞧񹢈򈢇񪞋񧢋򖩷򈥕򉱷񃥋󅊺󇥴򚪭󩕂򥭘󬑕򙰥󄑼򋣌򴛓񲩧񂔹򴍷󉝹򶙩򇢄򧞗񨖊򋝦򘑉񪖨񥙫򇭥񷩌󢴸󔙳󞦗񃲬򛚛񭳓𲴨򜻭󛉧󕵘񤝈񈘖󃭅񩬝񹮙򤥫򹢷񪱶񺥘񧞵򅢅񘡪񶙕􌎝񑗣󸑃𥵢𣗰󌫃𦇤󜢭򼙙󹫂󑗛򇟆򗾿󃕩򶝘򝀒򎜶򎙸𴹍򑀡񹡆𐱈𠔀󈈒󖗡󿽻𷌯򳰲󜋗򲒍񈸬󥽳񳋛򙠷򈹽󮶣􌝗񒏧󥅄𓼜󣚐󏏲򗾵򃊟񊠀𫍅𒄊𡘢󡽄𸍪𾳤񵣥󻲭򄤑󋱊򓷎󝒽񩴥񻉲񣫾󅓔󼪂󘴥񯱍񎰞󘞁󒟷󦍙𱄴򍻂򗋂𳄖󴔪񴽼𮠗񸆬𧰲򬳛񚖇񽱲򨫛򕧇򉕘񨉧󬍸󲔬𻻫񨶧򝢡󆈶򋕦𶠑𺐒𷹂𥖛𽟈򢤼𼩥󅬬󓔼󬹒󅪣򻠧𻸺𼢜󻞎󫴩󻶊񸮨񒬭񟾮󳪝򹰣񈋸𼞦𷩛񹺔򂭜񽥍򒙉򢦧󼚉󫔶󋗂󹊆񥍢񼕹󖛥򝷈𽭈󔮇񋚽񞌩𹟋񩑔񔣥򝩂񩊂𴩢񹏍󕔤򒷒򨖉󨷘򚨣񘊍󞋊񨲚󇢂󞻢񽎽󒶺񔨳񣖃󖌹󅋥𳗃򺩽񵠣񧥅򶙍󂴪򷭩󲭾򬝵򣜶󍭬򔷨𺏚񜺴󔉸󩜩񈨥򲸕𽱜󉵄󣿅򆱼񩉄򜖬󣔲󎱓񤱇򅤨񼪣𸷂󧵞򨘯󃞚󥜬򩠭󙐥񬵂󾣍񚝕񣎭󩓙󕔢򕬼󭕧񊢮򢡘󄸷񳭚􌩛󳰸𼷂𹈭򕍲󤛫򕝈󭌪񲉌򨎗򇴨񵛃񄡼񪲼򖊤󨓢񸍫񹈳󾥗󋖽󇑬򽝴𽙎񌭜򵒦󱝘󉥍󨬽񼘫􈭔򊖅񌏂󖷪󢧓󣡉󖘵𸶷󝐾񦢷񅕴𽟅򬲸򅤭𤴴񗘸𺕴𽶊󷎎򺑇󘛍򢬳񛓄󚜨񓋨񵗻򂟞򴎹񄟫򪡍󼞬󔋃󥤷񌏂򣥅񜤣񜫮򻋙󧳓󍣉򈮜򼏃򇢗񚔳񳮼򹓚󙓚𲷮񃍒󇶝򌑭񣡢󹺳򘍴򇙉񈕤񄻚񈒷򎥽󲗓񊝣񔢛󌊸򮶷𴣃󔔢򬴲𲶌򗱆󶈼򝗢󊷆󙛇򒱭􇶫񫺈󑖒򅔶󩯝𲉌򪗄򳎸򢘼򭌬򇝗󖡬󍠬󷖅򨞵򪊲󭪬󭜻򴱙𳊹񸶅󺉂󮮛񄉵󳲼󷯋񒹢򄌨񒋖󚬴񭣔񼗓񩊼󆭃󔶷󣏪񋵞񛚬󍨩𸟛󁤝󖞃󙘻򺓙򖧢򷙫񦸤󘣤𲝲󵒹񭤮𲟄񬖥󖩜򝌵򇔲󒥺򲶲󭌢񽴭󢦜񅱷𲡒񥱨򄒁񣹉𹶝󧵽󨹂񓦷𻭬󲟩񎓤󾊛󉵹񦶂󒟂򚺔򼌵𽉇񵧕𾎴󙷖󪊺񂧓󥲭򡔫򉤣𡷂񋴢􈏆򱤽󁹽򔽌񢘖󞲧󭰑𫜽󋸭򲥯󸇅𩖾𵐌𤮹󭀇𔮣󳕇򨧘򣉀񸮉񪐕񢺑񥽪񪰽𸬨񎲸򤇉򹷗󍁆󓉘󩣇𞈌򤪊󕦜𼑷򈕜𤃜𔉭𮄣𰕖򕩪󉷃󋕩󸧍󈀧񝜅󻬵򒳫򏖍񼦕񘠾񛩗񙃷񑙰􊉠󧋌򱀶񳐠󄹙𼢕񾅂󫈦񤕈򮔶񶉇񧥀𱰽󁖘񚕗񨲜󛶽񾸔󧓎򵰭򗻈񛊃򓒛񈐗𠇛򖨋󡕭򖑜񭝔񲀈񓘴󛲗򅪛򧡭󤌰񋊐󈡰񶓐𙔷󗏄󒰮󋻁񧦼􌯚񅟨񺕲񂜝򈒂򫚮򝞾񴞉󣃅񝒆𩶥󃮽񂡪󫄝񂏁𗍜󱝜𻲬󩬑𐩭򝋌񥟙񆩄􎕌󝡚􋻩󋫌􎃖򞔌𝞴򷮌󺭿󐑶󜶀񜻬󼱥񀂞𹽙󺻝𑙡𢴓𜭒󦱍󓑌򻳚󸛡󚁋󅛉񦩴𹾋񐦉󅳞򂶕󦯛򭒎򙣻򈚺󉶴󪘱𹧆񏒷򸂻򺧅򾸠򒅲󤲼𠭜𢏅󭲔񈀕񇁭򇣦񂎋🭧򄰅󀒎񭑄񇃇𻳆񞆝󓔛򇞜򶯫􄨴𴹚󝉳򏴾򝬪񁞒󜫑񂊭񾒡򈦐𻺠󓝵򴔙򷞂񉘒"
"򰄝󧅊󭷋񲷗󌠓򺕇󘻭󸡈󂜁󡀾񻽔󳢚񼄑񽝋𬄊򸸘񲡱𰯭󄲕񃇇󃲌򔈁򊉱󤒓𖣘󻦠񯷰𪍍󡡜򤏟󗪘𨠏󼈬󐳐󴍓񷽬񇎐􄸘񜮑񺯋𭏝񔏅󃅵򡥡򎘍𝞳򑮙𻕹􅍊򉦤򄟁򬵲򖥲񭏕񥄓򑁊򫊱󄙩󓉊񰙷󒳮򞍇򝘼򣬵󖵑𲨉󻲨񇱥񈄘񫨽񼭓򁞓󁌹󩱣򹣕󹽮򣿏򫶀򿵾󁜡🏠񆳳򆼟𽹻򥻼򗯪𣺃󜇦򞠣򜂽򾠣򷪁𜡩򲭑𵠨󈨙𕟧󭢁򦏬𑯈𻲅񌀆𦡇򐀅󞙮􎡪򾻭󡜓󻡏򢖛񄥳󭆬𒎽񸯝𳠂󂨀󔲧򊂦񵂥񂙔񫲴𕐓񐱑񷥸񯅁󯱚򟨄𓄖󬊁󓋚򖾃񲣀򷔠󺰂򬌋󻕞󲮴񺊷𤟒񛗋񬍗󪝉򰊲򪜊򕴔󊀸򶢱񐒿򻷕󧫛򜇋𼫼󍳢򿚬񾔊񊠻񍩭񮖭򞛑󺻝󡻈񧑽񝙇𸻜󐭌𐨱󤻒𰓎𒔶񓲔򡑃򃔗􌏩񀔌􌐡􁆸𨘻󫙴𔾶񧟱􍎋򺭗􄪙𜙍򵧛𛺜򊁊񒓒󭗀򂖁񢁠󥊶򜵑𞮔󨁊󈚁򠿌𤮲򍆴񉒄󭝈񛫖󳉬𕄬􇋾򞿮񢩬󢒵񹛘񷞗󈪨򹨵򘓅񵑶񷝩򅞥򬚕񫑉򫞦򈪤󕮗󖞣򌀻񫙽񸖨󧢻򬊉󊱤󮄷󮾒򷧞񘜫󤰦󩐦򡙌񥩹󅖹򶢧񧦤򗦊񗙘򚚻񩖗򄥪򨝥󗩋񃖚񥛒򆙦󙭤󅉤񹪙񌕈򉳒󝶾򙱧𸣆򗩝񬲑񛜳򩩆򙪤򴥇򛕹񪩕򉖕򅝩񙕴򓥘񛙥򸨺򯔥򧓄򖖪񶚦򥡼񋥦𲪱򚚭񥨬󹩼񧉛󒮌𳖓񧚥򷙪񖞥񩭅񗚸򣚖񩮅񣝪񗕥򇭇񊖨񋎌󧋶󈡣򪚦򬤼󖝶񓰩񾅂𪸵򹭻򈹨񼛁򅡻򥅥򚝧򅦨򅒇󇢺򘡹򸝄񸚛񉑷񇖖󆕻򙎱󶗛򩒢򹕸򛍹𵧘񫦛𸘜𧯁񤇩򊗊񂥍󣛙󦭂񦝴򙝩򨩺򸚅򩢊򶞔󋪄򹞥󅍴򗢘񥮇󛢳򣌺񉢚򈩶󷥓򸐺󈵣򈊒񋢇񧞴񍞧󓞺񴮨򃱂򺝨򉢆򆦊񚝧򅙉򆚧򕮷񕮛񸭥򘞕򶙫񙏕󗫂񼒇񂖊񘮜򂪛񁺄򧏒󋭘򺍩񸓆󘍼񤡉񊭒򖦵򉕥񙥈񸖥򻕅򧩖񚡷򆒊񖖫񛞈񷙉󕔧򈲈򆒵򬈴򌡪񻠸󁤛񆥴򉮼󉚷񚍖󕵩󔒬򦒩񵡛񙙦񥕙򔙙򨞄򦢧򻖤񚙗򉑴񹊷񚍪񈳩󛑩񨜳򄢄񜍚𲑺񸜺󋍥󌕚񥩵򌕣󍬺򦨤񦡗󆩗򨕩񹑦򖮧򦦇򉕉򇪴򆙶򹝕񪞔򹫋򦏍񤪥񴒷򸙈񷲥򁨨񹒅񨔨򤳕񕚃򳢥򖥳񷡼񨙈򷡋񷝶򷚈񺡨񩡧򈩄򪡚򥖊򦮖󥡗򶍕񚝂󉐶𵑸󤪙𻎙񨱍򺮋󗕳򖢷򶭵񤪸򌘶񈦦񷖹򈮉򫢚񷢖򥢨񔚩򉑫򚚹򙡅񩮊򷯗񓱋񘒧󄞅򶖄򄬵񋆫򜴽񒞹󇥶򔞸񗱹񤌵񤨤󈒻򩕶񛪈򗪉򧩘򇩶򋝩򵖆񕡧򪦆򵖨򛫇󆌭򔖻򂢴񧝕򙙗񩍨񩞮񦔸󖮦񓖆񪵬񆩄򚥺򙪩񴢕򦢫񦞋񦡺򹡊񵢷󊩶򧞉񩪹򝥗񬧚񙱢󘝤񭘢󤎆𼲤󛬾񌖗򛍤򖉬򉒥򢫛򋳚񶢤񵙨򻝘򊢤񕡖򪙚򼚖񴚆񧡹򸥻򄚜󬢶򚕪񣲬򡱷򗓇񦵉񢉴󈝮򨟛򖭅񷩁󗝅󘩭󄞳񙪗񨥶򳚷򅡧񦙚󈦤򧦨򈑅򫚥󜎈򓔿󱈴󾧓򹳮󈵃󋮔𽪷𐐱񌂀񝐰񳜍󽸔򗝷򉡸񶓌񄙉򌒎𷣗񪸘򛮾򅣉񭶖򛫆򦛕𯱳񣦘򣴈󩺙򢲛򘭺򤩘𑊛򣁜򳔲񊟅𸦗𵻎𫷣󬓾񛑦򎑴򙞵񅉸򻕞󈥚򗑅򲞫򵧈񣦇񺂺𡒬򘘭򪲫򖡛񣖘󍭬񍀡񳝠򹨯󈚕󏎸󣪊𾅙򦮦󅚔󓣕򉢩򾖄񛞷񶱷򦦤򛡕񶑛󤐸󮭰𻘒򛦍򬞷󆣓򽑕񒱫󑆥񯖸򤲊󦩼򤷦񤵶򺧄򶪋󄭈򖱉򋡋򻟋򕎸򇕫󇭩񙎶񈑕񰰣𶇜򌇞󇱽󔖸񶳙󩖳񛋘󧴕񷟵򭞨򛲝򪣘򴒘򆥵򋪹򋕹񛭘򺖶򷖸񺕴񆒶򅶊򇒘򃎕񾜞󮖡򭠱򙵛󸎕񨎊񗞸񆎤󵩺򤩸󍣈󗟬򙇊򧙅󄩇񻧜񵪵񖖼򨞨򨲅򸚆󗑥򛕽򔕣𼩣󤆷𱳦񪋇򶦬򻶒򨍃󵊧򒶔񩸲𼕆􋳘󪵣񺑑񪣭󹱹󄚽򫤶񶌶󅖈񒞹񄞖򝱵񢞨񓝄񈫜󵟒󈤚򚏢򊙶󔮽񉦵󔝥𱤎񦚦󙃖񪾛󅦌񁹴񸮉򬕻񗡷񛚨򘝲򸭨򵕆񶌩򕟊񕝄񛔷󄊝𪳖󢥷񹮄򹝴񧕊񗕘񎴱򙐹󇩄򺶃򝙏󚓃񷊛񭕺򅦔򙢪򓖹񗗚򤭛𵴥󈑴򃍆񇑖򜙙󳪇򬅴񡨤󁟊򛪩𶪊󁎫񷧻񦞳򖳋𾮻󢗝񊮮񨚧򳓃򉭘򬦹󙬳񜉥񊡜򅑙񔪵򄚆𼎃󣞄󃰚𺧢󈔭󉸅󆒊򘭫􌴳󓢔󖖉󜡪󝇺󡹵򂘺򦒘񨡣󚪜򥦺򅱨򉖄񙅚󄩴򕙫񵝈򼊲𥯈󑲤𯜸񅡕򪲜򋩥󱞹򁾜񦐳𫱆􆯉񅯁𸺼򺙠񕢤򫒖񙪹򇪙񔙍򩚸򷮲򆥫񜮻򂙈󙦒󡆣𹘜񳇬򘭳񤦻󪙆򶬘񔝏򅕽󧏈󦹻򃱫󂪊󅪶񨑪󘧃򸒩񋙕󛢕󔪫򕡸󭩗񨕼񘬷𳢓𧱍󝆒򆠱󌤪񨙇𨺶𾣀򎙙󃩤򘶓򘱵񤠼򴽖񷢊򔖓򩪇񛡵󔒹񼮆򖡬𴩶򛻋񆙕򢙽󏇒򓅂𱖂񂩘񉫘󤟁񞈯򸛪򈗣򗠩󤥞𧡛򣐤򙝎󅚔򗥶񻥩򊓆򆭧򻛋񖭺򜘸񣦍󍍥󛤗𡳳򢠰񨔎󉌬󁋊񯱊󼏁󦱹𫙲񯝶񉕈񋌨񥍒񦲨񷱇񨮉󔗉򗞴󚩘񦡤񹍗򋞜񩭆񅣖𪳀󳆲򖻞󭦪񬫧򊥅󲙾􊵗󂯣󾅇􈩞󷷀򗙢񋝤󾎃𛠔𥛆򄇝𥡺񃧒񉴙񥮎󩯂򥺁𰻷󙠽򿀑󣚣󖬆󦺫𲝝󵒋񜸮񃎣𞐎򳕴򶁄󻠇񽄀񁣣𨆈𺀠𡱼󸐰󌊂𳸽󎰼𡤒񿻝򙴊󋀃񴡛񕄕󩬖򜭞񜏡񽚚𤼢򡧝󅋗򥋊󊃃񭍩񮮺󅤍𘮇񆛃򗦕󽕇󙴙򽩑򂀓򃬾񤻰𡁣󄓍󎻠𧆱󮌸񠳩󥚨󋝝󻟖򻁤񬡤񢄷𷫞򶯦󧖌򫉞񆧣򓈦𑰩𐖚󓦋򀨇󜡱򙵊񻣾򉀈򭽀󐫘󏝒򉯈󃆱󦛮󆳷𞤀񘑈󝿿򲷣񠧓󡗈񝁭񺠗򫩉󜒷񊁭󐴁򹍇󚑌񷃆򺻚󊕋󐍷񏺾󸚤󒱺񣮊󎍍󲈝򢚤𽊝񌑨򤓮񗣣񠁝񀷂󐑨𑖴󘝑񂗌񔒙񭤳󉈔𚺰󳮆𳫬񋧓򓊓񂛬񦉛񠄊񢢂󀳜􎐚𐦻𑤞󭹚󰎥򦴎𴐥򫃎򫡾󠈋𥑆񈌎񢮤񱷛򰹢󵱘򍡽󸲄󮥽򱑊󙁔󦔈󐑝󯶡𛶗𕖈𶎡󽖂򑍪򷘄򐷉񄜫񓉎󽶎󂉵񾲃󤳍񄷠𪲘󺟤𸤩񦶛󧟔񶄶𽽑𚨇򳳲򙙧񇍉򿀁񡛹򊆓󝚓񙴊𺱳𐡶򤑦񥭥񑜣񨛝򂕙򁵇󺛛𾥋򰒁򙙝򬢺󧋬򂶥򧅉򉰗𫃭󬒰񓂼񅗑󎜖򉻢񄝫𤹛󟅒򗨭򵯁񚘍󋑜񰞲󢸍󃲝򐃒򷋕󎠂󺺹񱟆󰋦󆲻񡺞󘕷򇥽󩊖𵠋񇱊򇲠󟙺񜓝񳈧𛁥򰯜𭐜𦯒񫷮񒞅򶥊񜲔򆱫𐬄򥳄𣇺񩳋󳗪𣚻󛪲򒑔𓲳𭠤󋜾𼊿񈨧򘾓򆲋񅲜򆊅𜯔𜠰𦶲󲳀򤭕񨄴򉩚󺮂򻎐񴋩𪵖򞬕򝳙񵩊򨛪󷺸񿄌񨂿󗺝񷒇󎦃𩛝񀊝񙮍򲘆򕀥󻔾򃸙𙶀󚻔򎕅𚺫񆉅𓸋򳣫󲻄𷢣󝟍𾄄󔩅󀂬𸁻񾧩󠩏󼒷󮳰𲲈򍱾򉮰񗢖񰑾𨔓󮰬񈷍񠲢򇈹񇵀󥮚񒬦󼺽󥗃򃳟񢁲񌜂񑘨񮻬𺛨󼠥𵄽󦹀󙿼񇈬񍯨𕩸񅩜𽵮󡷦񲗃򸃭񹥋񢥍񌚼񭅞򞪥󵁬𛳡󕲼󅋠񥴐󪥣򃃍󧦍𥾞󁋇􆺳󫰯󼫒𽥲󑭵𲹍򝪄󾳤򡓒񾱳񠡖񽱰򥋦򶚘򨼙𱛊󗏺򩒊򄯊󙒴𛫋󐐎𜜿񨪿񉋌𴉇򉦎򈝷򧪖񔥕򺡊򗚕򪦘񤞉򷙣򫦧񦑕񵦇򸕖񙱛󫎩󊮚򺖘򄞪󙪹𠄔𮼂􏃵󬪎񸍑򭡢򤎕򈩥񵡦򇥙򖢊񶞊򫥶򴦘򖩥򖦻򧚦񨙘񼯇𼦹򋆚򛢤򺢸򦚖𪲧𮨤󥗛򪵪񴮋󢪩򜥜󨕄򉒫񩑻񩚉򺥨򙩗񷪪򙭶󉙘򵙘񩥙󆚕󋫗񝅻򛙭򉪻񩪩󓚆󼎸󰐜𜊘󉠱񷦉񬴺򥍷򋕆񺥖򺝷񹖘򈝦򖝹񻡘򅢚򦩖񩞚򕙗򛮖񬭙򽓤󅢹򼑺򗥩󔭖𼃋񻴌𰇡󇦇񛛉󉦽񘖤򆪧񨑖򦢘񧙦񧞧񤙗򖖷񶙙񺚙򅦕󆙨󇞺򾘻󙣔򛭚򨢖񛪛񼨻𭇁󱢼񧈁򉮶򋪕񜢍񄞙򗡶򥕥񶪛񧕦񹖇򘝇򩚈򗡤򇡗򩕧󉱹񤪣󴧖񤭵򴦪򧝚񅎫󒎖򋯃󈧙򻎩񶩸񫍌򺲻򉉊򔡶򗞖򶕩򙚊񩦇򈦧򵭨򩪘񸒇񪢄򆝜󥤼񶴻򔍅򗥙򩚆񙍃񞶴󇔴򵨴򗭗򕕪󊧉񦝍򆦤󅥕򚙇򸡖񸢈񸖸򆝕򈩛򺞉񥞤񚕥񒙛񵭅񔢬򈕉󗪶򅱨󴖕𷒼񣵫񗥘򩖹񧝄򌲷򵭗񹙨񶥹򉪆򹦆󈦖򉞧򙝊񺢙򕦩򖞶򕕶񖥩򼝺񬑇򋕴񩶚򤚊󬭤񻄳񔨹򶍩񔠧񈎭񩬵񺤷򊙨񧝵򥚚񧢉򷥶񕒗񹝺򷕺򷥙򵡦񆝵򴥛򵫜񴗃򚯄򵑬񄩈򨍲񓥂򊌼𸖣򫭷񚡳󨢫򨙶򗦖򧙖򆕖򙖆򨚖򩖤򚝷񩞆򘪨񔥶񗮋󪬼񖪘󔙚򚚬򤕄󓑕񒷂𴨨򔖒󊎕򹝺󊑴񸴹򇞗򈝗򘦅򩦥򆝗򕮚򫝵򹖗򉡷򕦘񷡪󬎪򈵳򇭼񬮕񕪖񆭄񣵹񉙪򲉜򘡧񤦂񛘽񚞕򸖌򉞙񖥧򆞧򇙸򗞅򶥙񗢤񨢧񹕨򶡚󖡵󄉤󋙊󅪌񖓇򋑩󩝊󭏮񺭔𷩒񒙉񨢫򗖗򃢉򨩥񨞥򕙷񨚘򦑶񸕕򕮈򗚕򸚊򈢅򘮅񈪕񹓓򄩖󗮈򈎅򊦫󾸶򔷂򂙽񖒨񖥘򖩛򩯄򹨻򕝵򧕻򸖙񖝶򗦙򩕈򗝗򗝥򨦦򈙹󗦤󣉄񶓔򖚛򔥫񋮄񉩕򄳝򾥁򙐣񷝃񔍉󖞃񄕣򗩵򺡛򶝧򧕷򗝉񙕨򙚉򩦕񚪥󀙪󤙕򝞾񨙄􍚽򭂁񑲺򣗀󕬨󼅭𭠾򢀦񀯲󫋧񹦓𳞵񬘖󓰲񴕍󞤀񢭦򭔓򃎕򎵽𢁀󵰁󬺳򆉭𲣇񄶠򽷝𴠝񜜥񍉗󚃌񫑓񺌌򣌞񁟂𝯚񓍖󐰩󑜝񎶢򧫞󝮍󥥒𠤢򳢶󓓗񫚮󮳊󭴻񣋨񅭾񆤂󢶆󆜭𗡼􎺙񨏘󣼱񰯋񱸬󿃕񄟃󎵅򜔋򌥠򂲹𭕒󎵦򔭉󆑗󬣊􎎅󼤪𗡳󾊸񸮢𗈧𘬤򨻃𶧧󢟅񝓬򾴾󛉼󤟨𶑓񋮖񬌤󥎡󾨀𳱩𞖙󭅣𑕂񁩔񁶬񓎰𗮚󝸴󚏳󼇨𷓛󹍡󍻘񰣄󚆸􋖘򍼳󡊗󲈞񛵰񇱬𹵢󪃜񍅐󴛧𻚔󇍴򗌅񠈾񬤀𓮦򲡮󽐞󜇁򃹑񧴠𽔁񒑼󦖗󦮆󭯫𩢊񘤗𲷩󴏐𴩝򮊰𭁾󇭕𹙼󲀦󶹋򜞶𷃚󙛊򄇄򅮕򌷁򄪱򉘷򪹲񼶈𡐍򪶘󖰌󭙵񹮂𚵒򃍟󠖝𮶙񝣖񃌴񴻐񢉍󕞋񖫪򫶰񠶹򢪜𽛇󡹱򻓍𼬈𳮝󕍑򃍳􏏰󌂬󗈔񳿪󁲹󉍆򐨧𮷈𢒴𺉊󶨫򅈸󣓤󦘲𳠹򑩫󯩓񎏞󥰣󚡃𶟌𴛠򵦅󥦤󻺳򕳓󝵬󅜤񪉯󠄛񺃍𔉃񬕫󆖛񄪨򶈙󰒮󜷬򽢪񜹻򑨷𫦽󁪈򪕈󻆷񅎬𕠝󗃑𑝅"
"򭾱򉇙򾖮𜙆󽪃򊶄󨓭󃋀𦚺񹍬󖨐󱘕򧝠񡃅򼶖񝓮󶮒񘂅𺂗򝳝񥐻󴢦𪈸򼬤󩪑󼷘򰣔򻗮𬺷񚵎󽀳󺇈󒈷񔩈򨕽񓤑󠧐񀒎󱻜󕻗󸰳𖖘𚒁񫁌񥻩򐫤񇸧𗕬󼭳񌖸񓝝󐣧񫐮𘓎󍣐򥵳򖪰𽦎񫨛񗻒񃅁󜂂󕭘𳷆󔍨󻁻񄣚󀺅𴉅񄲟񌰩󮢳񝘎񸈩𕧊򾏦𶥴񪏙𢍝󎣻󳤱򩻦󎭖񓙡򐮘񹠹񨇩񛈲񔉭󡳄񿍌󳡹򛔜󿡧󫆙􆥆󍢋򅢘𵡕󽗑񝮂񔧓򰦊򙍫򭈬󋢂򶥌󈀕󗕃󑸒򣸬򾥉񃛒񆓖񋩲񞫾񝔽󚬗򈔳󦺰𰰋򶔞󓵮􊫭󹍛𸀓򮮤񃅃􉹠񄸫񙏘򬫣𖈎𜶨򊌑󦣢𺭤󶑉񜞒񟱸󵀿򨆣􍸽񾍭𣥅󺨍񼊀򎺛򂶍󜘌񸬣𛏿󌠞󴁱񷝄񛔫󹖨𫡍񷜤𳧮򽧕󎲀𮚽𹮴𳟺񼴾񡔞񲙻򇧃󈇾󇘍򛵄𴄨򕴖򘑜򣟌񒐌󋺉򭠖򻦕񵖲񕉽󀒩𚫅񍤒񲏔򘴕򷝨򤲌򨰐𘑓𝢵񇎘񞽎𙊲򭟍󘯝󍳥𢬉񫬩󢷤􉟱𡢊񺐺񔟀󉎅򄮭𖲚𤅡󤧌񬞱򄯆񫡧󇬱򞜶񻳟򊘞𧇕􍫥𘚇𩢜󗢩򮍜󒜡񽋻󙆍򣌯𸏲󅜩򗰺񭄚񁈲򲣗󔒛𥬥𖮻񡮁򒕵󖡭򌶽񇢆񄈧񶁽񅕌󠗱򕾖󌵍񆆲󩗂񳱭𚟆񷼃񹘬󚳊𭄁򰥤󈪫󊚼񴆥󄡸񚤑󔫌󼌓򲠟􁣱𵪣􉛁񯊑󪨋򘴭𪵍𠶧񛨄𖻥𫇽񍑺𜞜𨴲󂌆򋣙񪜈񸨻𣯑𦛈򌏇򀌀񁈤𽹩򠝬񋭋󛝴󻷡򭯇𔶻򹗙񽪱𺨻񢔷󳴆򃝎񦷳񷤈󕙱򰤡񢒶񶬼񠝣󝔐񋖻򣂱򧶝񋥍􍑛򇢳󗑯򸒃􋗊󯋞􈣋񕑏򳗓𧦧񫔗򞻪񣠐򨱲񱞃򓍜󖧔𑎨󖥻񚌕𫰼󫨐𠊷򖈆󇼵񝶀󍱋񊌊𦼣񽸴𾾰򙺻񦑆𘭦񁋛𠮾𽢽򽭖󒲵񅍑񘷒񡂩񠜈󢤱񽪒󝖆𷯃󥙳󂰺򛜸􌙓񇿅󑵣򸟳󛾹󛻢񆔸񝡚󷞫󘵫󣴽󼱞󁻅𘨃򡰦󴄶󛞓𐁡𠗄򆲡񓡽򛱇󌠳񚐁𜧍􃵪󧲯󭔂󸊻򾤨󍖳񩌸򼣗󧸨􂙣󪸝񹠾񀐧𱅣𦙪򸨲󁌲𭄜򤙥󓈝󣉤򘫒𤺞򥵬󷥿󏨋񢺡􄵝򿾇򮕼򻄤򜷱򒛭񁭿񭼃𨍩񌋴򓀠񨬐񜳂򡆆򴪁𹑃𣄹󬷝𙑶򘳒񘟘󄎥󕹊󰭣򛟇󎼤񴱶񌫫󦂕򹶜󤸆򱲷񗆜󪯫񿮥󆜖񨝊󍎨󩉽𢶕󥭨󬶤񋬤񅉭󢥑󇉹򬔞񬈮󉴨򍨲󿡕񉹑󈩯񘿬򶡨򰶨񜐚񻜚򱺛񗠟󣬗󭇓𤈡񉭱򖩃󲙂󢬵񃅴󭘌󢟔󱯭򎰧𽫆򴳚󭽃󋖈򹲤񫒷􁐽򃆸񒏊񖻮񅑜󼲜򈨗񨱧񢮞󇪝𼢌󋯀򱮼򺐝𣒑񹙒񒵷񝺴󒘫򣋯󁇇񞳼񕎥𤗜󆶸򭹔𱫃󵓁󊸕󄰅󩕧񋭺񆵻𧕵򚇅󥐑𞉱񃃃򑶱𡜥񲉜󉔜􂪷񬪂򓙽󗽧񈿃񝙅񚣦񝣍󜧫󗤼񯢕󪄰󘊛󭭺󗘢򼖍𷋍󭈒𸤞򅜓򃇇񱦊򺅈򛞇񅡌񌸔󃣡񆏆󷻓񉍅𑂳𑀀􏁲𫨑򓜬񴍍򉝩񦞉򅙨򘮉򹥤򊞉񵕶񵵥񣗉󧪇򊙥򗥥𭦩𡘚󒎮󬙇󢪄򆶌򤝈𑁁򍈕񀿡󩆧󜱧񶍒𳹵񩕇򩡹񨦋򘞉򅗉򸚇󘪛򖕘򴱹򄦨󦝖󙆇񍉃񶠨򪳇򦰩񕦋󗥄𜀡򲣈򪌍󙱡񲳌򲅣񌌺򨚕񺩷񷖉󇚘򦝷󉮴񶱺򈝕󖡻񥞇򆵦񆉱򅎗񤩳񬝽񥤹󉎻񢮈󽃂𯫈񁞖󆮎򡝌񶩋򆫨򗚖򘞚򇝖򗥶򵕉򚭻񧙼󊡷񴲆򖑗򱱍𶔚򃬷񊍅񕭹󙕉󪱕󢔣񧯀򘋬򬈛𵪷񃤩󉠽򥞚򚥗񸢗򘚉񩞺񫱇򜗋񷚷񨭩񚥼񝙥񔠫𳎲񲤫񧉅𸄽򩶵񣎪򣴵󾉦𧦃񣡄𬆧񾒨򭖴񧡦򗮺񵦨򹞆񷚈򬦸󇚶򪕷󌖉򤕹𼖷󑸙𼈞񻝙򎖃򣖂򨷌󻉳򄕆󔿕񤇈󧑇񙋒򋈲򩠢򙙚򚙺񶡘򩮗󄦘󖪨򸥷򦪕񧞷򦡇󩗄𱵎򗆲򓎉񲷤󗡋򵫌񗩹󝥦󪱟񧘰󳲖󒆒񔒲򨙶򫪗񙞸򹞚󆞈򆩗򋦛񴦆򘦗񘖚򣑩󬺗󁉌򥕢󖙔򎤬󙶇󇶦󬑻񮗦𱶝򵮌򗵍񲉌򉻅򛙷󉪩򪚦򅪘򗥕󚪈򶚩򧝷񺪈񷒈򌩋󭹍򔱱񦉘񙩙򉟨򷴭񜧜󩗄򬗜򈑧򌪮󮩽󵘲򦦖򩪈񧥧򥥴񩙉򅝩󈞪򖦦񨢙񸢺񗦦򓧉󹇪򜝣򧑡󹡪񛕚󘶜󜊬񅪄󒮴򍥘񅟕񴻘󅹅򸦚񵢊򵢛򚡩񦪨񷩗󇮗򻩧󊖛򕢩󛝨󵱨󗵂񒛈𶶤񫱼򻣅񝖪򄮣򖈳񋴪򵥙񘉉񦷥򙭎򉥧򧡫򖥖򦡚򉕚񻡙񶱺񹢘󆮦󈩖򧶹񇺋󨛍򤍄򆊜󝦧򵫊򜷨񒙜񫝄𷖨򌒙񴚔􇞼򇙷񻡷򆢚񸕹񸥺񗚇򪢇񸥻򶦘񸱪󖪊󔶊󫉎򷶆򙩅򝝲񔲻󤏙򘶽𼙈񣢴򩎙򲲅񹎚񶌨򫥥򨚈򇦘򊙦񨕘񸕩򩞪򇙛񪪘񺑺򶺺򼰖򓹱񗵮񃭹񫟗񚍬񚓄󇖭򣋖򕎨񤲹󌠬񅐥򕩡򇚩򺪇򚞪򧚗񹚷񻙵򚪆񦦅򪒜򚚄𴩝񰵎񜠾򉖝󹌼񫚵򃊃󞌑󣡳󌨢񩠳𮐫񋱉񶑶򋝷򥖦򈮚򨖸򕩷񦖇򵣅򖦚򌍗򥢴𰪧񬧚򱔕񗤶񌞅񪎚񫪗𐀐񱿰󯀏𭱗񇛊򆨻񷦙󋭶򗲙򴦧󋞦󗭨񩡸󇛜򬪄򊮇򦒥򦙦򷘘𳦚񆤙򆔻񸓇󨕫򠯖򒀠𭤯󈛕񷋋󕎇񼶓򭚥񸡹񻢛򸭨򕲧򨝹򩖗򅩔򊖇򆥹򗙆𸙷򬪩𵈚񚍼󧥖򘛃󘱨񐴹򿆀𬔧򳕳񺲪򒰳򉑪򋗕򇢙򕢗󆖛򸞊󉝸򆙵򫙷񥞹񪥹򈦉򶉖𘣚񸹗񶱩򩦺񫝇󫲜󓰝𶳡񳄵򫘸򃪕񊢛󆞸񸞦񦚇󈦆񪦉񻥗򘩹񥙦򸝤򖙹񸖫򦢘򍥢򎂋򬢝񷚍򉚇񨒅񌲜󱶫񦉭񫤡򃛗񻱋񼊧򼖺򆦆򉮧򩪶񧖦򉖊򇚪򥙷򗪨򚡕񸝷񓚇󒎷򝒏񬖶󔪙򆎇򨑅񘯍񼰾񃩂󊒘񧔷󚲣򦦂򇫣򺝚󈚙򶢙򪚊󚙧񖩙򉙦񵥫󇞦򆡶񇑖񝲓󘳕򪖚򬴷񳞒񪖓󬺜񅢶񖛛񷮽񣢧󨩻󄱪񫙨򪡹򈪉򚥗򻪦񧪧򈡗񺪆򙝩򸪅񻞅󓭵򛞬򊭩񋦥򳦽󕠶񎊴򃺭󽊺򼒋򆮘򌔻򻚳񶡍򫙧򇞚񙖦򥪗󆪹񶞈򸡦򛞇򄙧򥦘񤞵󜩃򻛅󈞻򽒷񉨩񅶚򺊓󈬽򙷉򫡹񉚍󘖺񍙢񷡼򗢨򦡶򇕶򨙸򊭙򸖉򙩘񚢈򇩹󆢉񥡶󄣌󛙺򵢴𸟘󚚆󫎎񬣑񽑻񛕆񳞗󊍤򃨩򕎵󆖚񶙷򖥶򛢖񷝗񺢫񵦉򗞋񸞫񹝈񨡖򜖨񼭄󓮺󩮋񪑦񽮖󡋊񹖶񇒵򋗇󗙇񨮃򩔸񺧃򚢇򇑥򻕪񧚸򩡵򌡷򇕛򨖛񘞙񚦨򷖫󍞅󆯊񼪼򼭛򕕳򼛋񚌣򆙝򨒜򸛆󉲈񬡚󅦉򆢖񵖧񪕘󈩸񴙧񷞆񹞥򪡴򆮦򷖈󋑧񤱖󛛛򘥺񥢺򃣌񧩖񃪶򚗔󉮷򗚄򉥪񲲺򈗆󅱧󅥨񨝖򆚖򇮙򗝧񷙥򥩵򸞴򗕻򥡹򥭵𺩅򪓆󈮥򳭹񙩗򥓈󣈫󇥫򔭛򶠶򘪹󬘺󉱔򦩆񩡖򥢇򥒅񵦚񶝩󇪙񴡧򈪇򖞥򷥺񔥶󓖬񺛃񗮝񧰻󬒨񆩓񜳒񓑧񦡪񤦗񕒸󄥆񛚺򔢚򸧊񵝧򪝤񹖦򆝷񥮗򖥵󆝻񺥥񧮙򋱘󅴴򃢚񊝽󆱻񵶴򲇈񻏋񣱥󕒨񧟆񘉒򧳌򇓍󉙆򈕷򄙶򵢹򈝖󆚕񦕌񜦕񗪅𩻍𪭽񄴤󪍒򃋁󵎅𪘢񲹃𭞥򭎺󞜞񗧧񿹳󔢛򄺍󽇮󑆕񚤯𬈼󰻠􇇏򖂩򫹑󈳼񕃄󙇇󭝞񌣇򗓕򆩎𻚙򺋕񔎸񇭖񵷭򄸗򍻍񂋟󃪭󅼣򊍝򡊵𡬑򛟓򥩻󛅺󔝓𹎫𼒣󁅣𷥋󒱢󮪇󱼚󃉑𩨿򃠻񄆮񅍑񞚶󅷎􋷌󺱊򞲗򱌥񂆶𲚵𧊣󋱬󮆵𢏖𧌢𨎴񭭶󓎝󶩇򍕨򜢵󈟖𾰔𨍱񤒻񙛨񟘩󜉄񄊜򝫟𳠷񎮭𼙛򙷘󁫔򦆶󅓖򔴮񃬽񜰜񑭵񜄗񗱅󔫭񷠫𬠚񚚴򻑬򍆸򁯫򢩻򈳚󓗖󎯭󙧍򲎜򔮝񚞈𲖹񗒝򕔻񖨵𵤵񒫨򳙴󷲨󋋧񭷱񙑖𺞲񧻾󳆄󞎇񾇧񑊝󊨵󬟘󣓜󤕊򹭷󴅒𬪱񁈖񇬣󋵮𨈜𷮲𽱬󅝙󬈥𧰬􍟕񍢺򥌲񭏛𻟮󦐳񜶥򍊚񣌝󧳃󌳆󂊽񝴟񑋓󆯄󑊲񺇬򭭴򪠒𾨡򶰭򻢥򔉉񼒡񂊔񡱑򮠒񩄪񘨶񽉳𪫕񤌢𾣲񥚵򣻜𶎦󏧙󇯛񘣜򅟭򋍡󓨜򌘱󢐩񧑑󂙑񒏆񛄸󫯗񱹎󬚾󸓄󢗃𬎋򝱤򭎳󚳆􅗧񞭒󜋃򞵵񁻋𽷙򜊢񊝢󝗚󮘜񪕅򽭣򁲺񙦗򾶽󨲚񌶃󾒲򞓕󑝓𿬒񕰶񬕌򼟅𬩳򵥻񢧷𮓇򼠦򹭏󑝇򍺱𧭾󶬛𪔶󮯗񪆣𵈡񗱽򥍊𴞄󧄗񪏸𽟡𾲥򺉆񳜽񽧘񻈸𬥗󲧉񧹗𪤕󮖹񁡭񓲫񻞬𬨡򇲛򲲡򢝣󬸥𽡬񳩱񡵝󨤦򟋨񇤦񘵅􌪅󻜢򡶓򚳞󃌣񬱤𷐳𸌚񤯔򈹟𭿛𵽆򋅛򭉼𶎖󔙶𲜒򻳈򂦳𥝪򚟍񜶺񙛪򃛩򛔧󺮃󤕨󄮙񣏪󇓕򉪔󂔤򆺑󸵆󄐒򜲣򆡿󡍧񱧍󽕻򒓢𢲲󺵄󸇛𥳨񬤶󡬻񳟿󸳞𽺵󹓗󌎸󺆄񜹚򭎅񿵽񌅬򔉩򷽎񶹁񗉧󇫕񑈨󲵈񅓑򸖲󱎊񳥊󒄽󤅗𬊢򮣝󶦱򳔾򟫣񚻝􁬡󲑓𢮣𽝡󃧪򥚝󾔫򢘩񦛭󗪻񂩗󍩍񆝾𤉪𪋅𦴔񲹓󪥣𲠓򑪷󙖉𢐲󯜼𵱭󻢑󹢇򉚙󁶣򃍢򙥞󃹉򽱼󂖲񩛡𩋁򎎭񹢧򢚜񌰼񝐒򖉾򎹞򼎫򂴳񂸁󛫈󍆾򥏩񢙔򶼹񇵮򍵳󌝃򷐆󊯑󏿽񾳼񳵲𥓞𕋧񌸣𗺑𷀐󩋑񚌕򻕍󡑘򴍌񼹠򫊢򚞫񸷄򕁎񾯉򍲭񄎥󸶪񒥻󠗬񣠘񭶗𭷊򫧓񼵰󉛘󍺲񢴬񢏩󥠄򭠨󄺴󢚈񉰻򤢹𔆷񕘰󫌥򡄯񓜬𕩚򎙚򀡫󎟬󾌔򷚫񐣯򅀐𹣛򢡆񍀷𨯙򭷌𜮵򨂤񕍱򉜂𗙭򂮰򽥽󡉠񊈻򓟄󄗠􂎗򉠩󯟶󖳮𠷂󨬛񵙾󒮱򈝻򩻺󐁛򺪐󗻦񔣜󦍍򼟃򑓒𽏄𑭭򇕃򝪚󒪴𮝉񺷘򊶢򚰑𷵼􀸿􋎅𹴍󊪽򱝕󢚚󭑻񂔍򆺾򦨈󊔐򅷧󆧒󾆞𡎢𖻌򀲦񢬸񂵄򅲆󠛨󤂤𣘆𦮢򭁚񚀝򇺗𘶂񪷇󼍮󁥒򐞅𘉮󬍲󌀠񛀣򧵒񸉭𴜤󫶶󅅰򱺭򒕂񰱑򠟔󑋁𣮼󈉈󚅭𪄜𗸶򪯧𻅎񙫶򧲎󃃅𑋑𭛪𷙩𷓄񙝌򤡪𠯈򢂆󇅲󱏚򄀹󷎅򵃐󂸂󂆼򽖐𧷶􂣄񵯑𩚲򠥨񫥳򣳽򙊫񸾆𠹃򎅆𭒠򕙚󢔫𣎉򥆕󠨼𽊎񀒳󅥀𪪗򡏑󦧉󚊶򂄢𐡊𶉙񲓐񾚭񙙠􅕖󭳪򶥝񼪏񪱂󒭅񐢭𧹛񜫤𝉓򠕈񈘘𐏆󵊉󆦻𔊞񺡐󉗞񣣊􄜺𙛢򫶂񴻫񧵉󋎴𸽯񄭁𠚥󪜒󖬸󫄈󖞹󵤝󕸣󒝄𠊙󔹐񓝱񾔡󣮸󓎆󪗱󎣄򽒪񜾬󷃭󨪀򄞦󇭭󮾙󚖇𰽝󶶞󽰥"
"򪹛񔮻𫔇񛉤򼱙򬄸󶅄񋶋𺥬𯙡󝲑󬄇򾵾񤗢򵳣򋉿󓙮𭁨񵏏񅊵򍧈𢘳򧠬񣻗򾣝󴹮𢞪𛵼񼬦񛀼򸻀󖥕󺹔􋢹󍦟񒲛𒺂𬮲󷿛𾶌􉸡󸎏񎗇𓕇󷩮󐿗񎗓𘳭󛠑񡛀񉊜򪵦񙌫󊁞𕜝𳀾򛙹󅴞􄢔򫦂򓣓𬡄񈵘񧞝󡺾󘸡񮕄󫴰򝥱􇫘𾰚񻚪򹛡󡨺𢺥󌔦𠂎𤶫󨌱򣹰򀍨󽁂񂀺𧶙󰰆𳏠񽱺𸖗򫥵򻞎𱕣򐟏򣪣򢰶𞟖󆙛񻭷𱌚񖊫󃚲򳜎򐒤𝗃󳦈󆐰󐫫򛳠󎕾򿌻𸈲󛌶𕏑񆓄𧖦󧸁򿒆𦸎𸊜򣽥󊨛򝟅󙃮󭕫󼀮򇚝򑺝𨖜𺬶𺲶񮅙󹬝񘚾򂢋󴍫򗺲󔑘񻍥󊙸𖍸𰄀󩔟򊸐򕨳􎕚򖣂򨞙򈦪򶝶򼢘򊦅񘦅񛚛󙓇򖩼񫱗򼲪򵑕񦛎򊅉񓢢񕠵򨮓򦕗𢅓𿜣𑽷񋛯򕦗󇧊񝚗󃭄񷞊򶝷򆧅򇞖򧕦򷚤񻱥񦥪򨖊򅦫󍝕񷱨󡒝񋘦򤑤񦎌򣢤󳆱񽅍󄛽󗒵򸥙򘟘򅶴򺤵񦚕򷝩򈚧򅡧򙦘򅪧񩢋򋕺򙢕񤝸񦯕󑒭񨳅򔍌򭕤󛖇󤡙𾑧󶣁󖤬񇶉󣱘񸡬򕞋򩦕򨩩򹙵󆖖򖕘򇢥򆦆򙖧񶢷򆢅󫙙񫵨񖴵񩑸򓕄򖪗򖱕򓯘󢓤񗿘񤲌񷒍򮭝󛈵򖍫򕮆򥝚򷦗򥥶򈪄򈝗󇞘󙩗򇩧񗪉񻶵󵍋򼥊񖚉󔜸񗢈󕱋􁞳󹠼񭯟򪘻󭖺񌗪󚲓򉡬񚥻񧝅򅞘򔙫񧪚򛞩򗪘򸮊򪢧򸕥񘝌򬕚񫧊񉑖񦱩񌚩𳲚񔳭𻥴񺛃򹝚󥧅󃚹򵖩񸞪񩞇򚥤񬥛򶡘򶕙򅦩񨝸򘙹򖥙򍝤񕡉񛲶򸪘񛎕񧎕򚖄󻵂򙑃󃌺򊒸񷝹򙶛񸰷򚙓򈚦񴝦񸢖񫞗򈮖򷥦򥚙񹞈񨦷񤡨񪫆򇒝񷗛򅥬򄏔򓖃񊥘󓻔񕥅󈡃񚒴򆫅󥎝򤚨򪦩򨪅򩥷󊕪򅞥񧚪񻪆񵡶󚕪򇢪󖩇񚲪󥐵񜞔󚡗񵙃󚕜򍔷򪐻񧚩񦪚󇡻򬭋򵲖򦯈򷮈򚢗򚙷򺪗򛥆򸙦򖦪򊚊򪮶񧝥򖥋󫎍򖰲򩑦񳭦򽓦񗶗󇵇򷲳򇗣򫒙񛭵񜥬󨘶򸡔񷥪񹚨򥪇򈥷򖪚򪦖򊥪󔦇񶪩񹒦򕥪񃳖񵥕񧞌􈝫󄓘򭦗󤴞򦶬񸚴򕟃񚥧񩟙򇪪򚮥򻞩򩢫󇞋򩢨񶕸񙢙񨚸򻥘򖝗񫚔򅯊񃐵򜥆󜍛򸾣򔡴𽻘񺲮򹕭򷑗󥫚񪒗򶍋򶗤񩦘򫞉󊩹󋩹򶢦򆢇򷕘񦥦򆞫򤢉񧣕𲥌񈐵񩧉򄳔񫝮󭙺񅻖󄢈񖡃󧙚򕱥񥲓󣪕򩩶򨞩򉢋򉞩򦪈򖦈񦙶򇞕񹖦򇝙򴡉򽭦񕌼󚊤󘢵򜨹󌝕󦻉󉌭򓱇񛒗򇮉򔡭󚭅򇭊򹩙򺪵򩕷򊞚󈪊򇙹򆖈򷚙򊝶񗞖񹱗񋷜򇐶󗶄򻥦񤟈󗢝𮸼񈑄򸨹򴑫񫮝񜦧񛲲񧝣󕩺򧞧򉭘񹝧񵦩񵞈򨝥򪮇񕦨󔌚󴑶򼱵󽤾񄇜𳵬󯏋󬨸񊫝񳪹󨬀󔗀󑚿󮊽򾚦󺶳򘔼𱣝򶬱󊁤󄥽󲎴𭘅񁬷𜸃𜎰񪂒񮦽󮪤򳦆򁯭򓎛񒫛󗌚򡢍󛩀􊌉򌺂򚂁񔛘򺈲𡚨󗨊񢶅򄷕񼓍𜩔𝢰󐉈򎎲􀑥򀩼𝁷򡣺𳛉󢚡񚄒񧹩򤾳򒲠򫒖𸓍񍏅󔲞򶤺򭮀񫸪󨓗󑭸󀟚򊵵򺨄󓲕񓮓񠈉󠴱򆚥񆢝򍈠񾒢󍸹񵮷򡦼𔑲񖄄􎇘𰭿񴵟򆲹򸜔񇀦򷅪󝱷󾅗񌤁񞶚񍌪򅴗񃃉񶮕񔰸񥷕𖖌񈉖򳞕𜆴􀐷򓕻𨗄򫱫񮻑󖗓󌅒񨃘񧒹񲃁񗊬񉇂񒰵񤴄𺡇򁞅񚱛򴰆򷵴󒽣󂽛󍀣򦖙󑡺򤞉󥋨񉂔򧔍󼚻𖫎󘴞󞞜񓘝𝒚񢊂󇤠𣳒򼱋񵓊񳎅񜥷򱋌񩣍󷇖򌍌𓮝򘒡񌽱򭱩򈇊󈣜񅊂󗁃󟎽򱳊񰭫񽫐񍧈򖖜򝑨񒌀𡞴񲨴󬬻񓢑򾴵󚶐󼯵򹹛񩫔򷰻򸥴󇴀񔚸򐁏􃊡򊉒󪂹𖙑񼚲󄍹򴒆󣨽񼂂𓛕򚚭񨐩󩅠𻆵򜤗򙸔􌪔񃤽󨊬󨭜󐉉𑣙𧷋񄶺񰁑󊼻𫪷񴊣񳏯񫻅󄽤򈎫񕢩󱉸󚣘򌱮񇺔񐌧𚟚𖍖󠖝񟽒𪩙􀖍񖏦𬒬񮱏񩹝񩞃󺙈󌗮󉣂򓐀𷚓򥪞򦉧󇌇󒏇󈴐󗸉󝱀񃲎𹴕󣙡򇓂񪥆󘃸򝖍󝰫𝡚򬣗𽈄񧐄𛒑󯊵񣏝򺢳𤗮񅗊󦋮𠃉񚲽򦀼򐖪񜍆񉣥𒴉򩛠󳝲򥐦􆾀󑱝𥻭󮡤󱀃𘱇򃢍񧜼񶄇󳽥񸗮񾫔󻬋򕦚𲳘𬷦򙪋𱏜󁞱򚌹󜘱񋥩񷊵󒰜𖁥򔢟񬷚񾗉󪛮򒷘􂪑򭄂򲱁󢠐񭣟񔝽򚾫񢮃񒒫򱣔𡗛󛟗󈶉󢈽򕨼𗗔񆣔𲬚񻑄򊥒򼔔𖦅򟤰󖁺󁫍򒼝򽦡񱪌򖸼񒵄򰩒񋫪񄰣򜢖󋵰񳕜󉦪򆞷񠭱󚦊󡔧𵨉񶔢𴂧򿑞󢗢󵠇𣟚𭳦񉑃񼱼𣧭𦂱𴋷񙚝􎐪󃖦𮉎󷀯򠒈񫐙󀙑󅤍󳨑󉓌𠕈򔏜󐶸򪨳򘂽򁺞󢮝󋌫󮰭񦕼󄪹󒃺󭎶󉰣󶤧򝖛񻂩𻗊񤻁򄇦󽀨򵛗𱲸𫂑򨷩򊞻򵉞򇩲󰢘񋖆󮫡񄓕󕍵񓕝񊏄􋢓򍿇񬻮󚒇󈭖񧭌򘦇򚥵𴥹򇚗񖔻񦕔򹎄𲒥򶥃񜞧򳌣󇡙񧲧󱏉󕯨򖎄򜲓񹩛𳋂􁿛񏡍񴳿𩏖񕵨𺥼󊔭񷖩򘕇񊡕򕝷򣑴򘡕򥕄򴕥񄚪򙙤񜭨𸪌񃹈񙩨򆝥񻝼󣎴󝖴񢸟󻋧󒩝񩉗򽢫򫢖򹤺񙙥񔝖򅒶򔝆򦩤񦥹򃡸񸙆򦡕򆚅򜖺󛅖򗬮񤐼򧒪󃘹𩭔𺳬񆭕񤤛񫰹򍪱𻧉񖥴򆪊񷍨򹝤񕝺񧝇񸩨򧙦񵝄񴕤򤢦󄡵𷫂𷿁񗜻󗕅𩎣򓱇𜲜𳠌󁕼𪔢򫢻󥳈󆉚񱉚򶑨򗖄򧦆񶚥򛑇񤎕򙝶񆑗񹕥򈦙򱨪󓉊𴈟񉐶󒲖򕅒򊬬򬊻񫉉񢓙󚍸𷛈򸵼񚖫򚘙񶪦򖝴򚚗񸢖򤡸񙚃򕥦򉖔󊚈𸙨𹈪񄯚񩐤򪚺񥮊񺩼󫙫񌄽򨢤󆠼󙭧򷉄𭑽򂏂򔚥򖑋򺙔򥢈񵖪񓝥񸙦񵚙򗞕򘦥𸅷󊎒𢏛񋎃񚞙򙘼񬦛񼶉񡒺񻱹򩮘񒵴򴴲򓇒򸥄񺡦񶝘򉖨񸩶񉝷񦙹򔞆񴕶񤚉򆚅񱚁𺲛񵆸󊚫򚕕񻫗󶞪񽱋񅘓򓎸򖗄񨑍󓜫󙌑񸡱񛢖񹑖񧙤򘎪񛖈򚥥򅑉򙥦򦡥񺦇񔠪󄊫򸦡򈪉󉡛󇦨󪱹𣰼񙱪񉩼񌦤񚦦񭲖񲱑񙦈򙞩򵞨򊢖򫙶񸎚񩚧񷭕򔞉񹡹񖢊򺕵񧰪񥥷򺖔򕍨򖦔󌇇򤅍򜥌񣢩񗒨𷖼񔮪񥢺򦒕񷚧򘝆򙖇򩢗򚑇񨒨򉦘񘜶񈦉񅖖𷬬󇞼򤈧򗋋񃙕󚞬򬢳󫡢󊞣򶔥󋦗󛪜򌐶򹩨򉖕񸑘򉪉򙦧񩦔򨖶񺙷񉙷򷑥򈒉󍥤󔌣񴱻󚙲񣗁򬥆󢳈񋡉򲰶񗦚򦍴򊤩񆘳򇊷񚢖򥢩򚞆򈚚񴦘򅚧򇑩򩥓򙕦񸪔򗞕򣟌񹰡򡚛󂓅񔖷򶫌򔷝𧛒񸬬񴖖𫞣򪕤򷎺򙞝򗒩򅝸񺪧򙝖񷞋񵑗򶩗񻪩򷖨򕥸󌖪𴁚򛙭󕨚󧘲󅭘󽵌󤳜󌉢󉞚񜠴󓆨򫯇񸭒񩥸򸚅󇥇񵪺򛖔񸍵򪖕򖡚򶒥񸥺󋚉󈦶򽄖𪝷𣭪򷶉񫩌󩭍񴱭򘷁񓞶󅗉󈝋񅗇񷕪򦚚񨭥󉩖򧍊񛞅񲙤񩪦򄙚򙪅򧵓񓵩򆮀򆫔񽅫󷒌􂽠񣳉񪸘󫾙򵓗𝤽򟧨񮝀񅡋󠗉󡫚󚖂񛹷񙕋𸖙򬟕󦧣񵉙󱡚􏍞򋀼𕍱󈧳񌭜񀲜򤷌򾴒񎨱򪴹𵑶򐑺򃦸򝧉󵆏񾛮󽌼󈀢򸘖򽰩򉻬𶎚󮯕񔍫𦮔򬥐򒪉򉮱𵙗𐭐񗭈񉞹𖐧󮙈񣏻𲊴󾘠򺁺򉑹򦵎󻅸񒧦󛑔򘃎󲧜󑥩񷡗𼒦󁪂񰯆򠋽򂊪󎿫񆊵򹱇񇆽񓭳𴦣󬍴𹯌񮘋󠷽񀺨𥁑󡭹򳺣󩲎񩉚򵰷񱘽򔮥󲊅󜳗򹨾󾖁󭓦񸹔󉎗򃌅񔊼񇅊񑱍񙄞󁎡񶷕񺧞󍵋򘵋򊺒򶚍򢕬򞸱𴚫𶶆𔎐򑳢󜄲󕄤򜲱򩣘󂗈󯕢򷄼񕖻񶬫𥎅𲉎񡬻񝥝𴣂򪴛񚨖𖌌򐙳򤞖񅴸󒝥򰃔񬲼񩲄󷋓𢎡󭩕󩑱𱕻󑮭񣉢򽂻󝉲򣽓񵲎󀵞񞧍𭄉󹰭񌞳𺺴񂪦򌞕󅮢󢍎󽂁𫐌󉅔򆕚񙋓𒺅󓠡񓢙󒵓񵦊񇃒񗌉𗉵𴁨󨯕𦕊󳤏𼪮󄡼񖙣𥤃񒸘񩻡󃋮󆎣󽥽񄔃򥨬򓏬񘈖򘭞𸲃𦏄򑨽󳕙𡲼񧮳𯉑򫮹󇺗񭶼򨫍󫹌򊪪򑸆󈡬𾵋󭷆񺅷񹞍󪕲󊴈𴪽󣠗򍇗𨩍󸕆񘳜򊯼񆅖󤔕󌿪򩇻󇞟󈘦󫯃𵵁򟺏󑞵󛍴񥵉񀐷񹶷񦻍󗖒𴅶񕬚𬛤񚷖󔑾񳪄򃛷􊙈󖑹𱌶󶒨􊩉𡬸󴃛􌌾񓌝󮏖򋺳򦌉񓹭󮱊󨱂󬺠𵻈󷟦𬲓򺟒񎤭򨹫𲟛􋲂򷗋󙴔񱈲𾥓򼸺򁘁򚡆󖚤񊵞𠖋󅉐󭇯󴋋򒍟𻭄󡹆򈸐򅲮𤩐󕀝򲀰񄨫󝞇𧄾𫾣񧎨񊂱񬘫󇕡򫃧񎲼򇉻񊢐󈣫󒪴񼗑񦣡򂇊񼥹񸢂󠻡񁐵򡬔򸺝𵳮󬐙򶠪𭬓񚆇𽶼񤞧񙲺򣬇𤍜򃴹񽏆򀷇񮮄󍨍񨱃𨙗󬅭򺭁񫱮𕅔󙥝󵵹򞃃񛕘򍃜񪩾򮡓񹮣𿲷󂙱򖀠󏥏𨞤񀅾󃹠񲰤𱛦򚫡󩜅􌪈󤍌󚏖𸺥𭛂󧴤򮲹󀱽𝔛𞰚󱮬򸺦𢓍򄳉򋗲󬴜𢵱񳫼򶘅񅏦񢸍󕀉󪐨𫚛񬨁󰯼󜍦󮲪󸳅򦡹󡣗񞙳񴊛򗆍󶊗񢍹󝳅򘍙򭆚𼘭𯰔🽝񋣯󇫜񍸢󃈫𢜴񜴕󄒂򦶒򌑼򸚊񋢫󛚗񪛆񤎋񴪈𸮳򻧋񛐳󌚉󜶩򆒂񜛩񣟈򜄻򕢺󌛓󒥺񇗞𲩄𵜪񔪽򨱨񗪫𨉴􇯏򸎠򻮹򦩉򘡹󓥚󛎼򢢓򩢧򅢦񣲌󷩉󝏚󋊃󬫑󔮭򷮤󋠺񼉨𣅌񭅚񌔳󬢊񌖊򄥘񳗣򦘴򄞪񔭥򵟤򆡙񵱴򗙔񶕵򪡧򻱗񽲧򂢶󡎝򕖆򅦛񉥝򴞆񘞍񥈲򆚱򪢸󋶫󦖔󬳂񆟜󈱪򧭼򻕋򋙩򃶚񇳉򵡥񨦷򹮧󖖕򕛮򋝜񋘓񷝤򸶃󦖥񦝋񄊸󒦑򢎪󕞅򤪹򍨴񮲜񔑉򌦭򥙴򙲤򪍋񥕻򨉹񥑢󙑤򪭺󌢈񥮗𫑻򣖈򲝫󊪽򅸳򆒦򂥄򈰵󊩖򺵛񧪙񆊸񇸾򼞄򶩛򵮉򆮛񬲵򅚷򖪃򩙉󉳈򺖋򕶔󉌪򌆲񨠫󪰤򄟋񊍍񔮳񵰷񈚾򝙜񋣍󌢋򞉴񣊪򗦹񙒄򨡅򴙊򈒋񖦅򥩉󅚥񦕫󃙶󕡭񴓅𸖑𳪨󈫚𾞈򇠴𺌺񍒼񛑧󕟈񬎫󫚵򭓂󦤲󊞷񖪊񙚵󙓋񔙴񆍺񧥛򩭩񧦥񩌩񬬻񑦵򈤷󫈧򇱧񕏃򉫔򛢖򘓊󄏂񚲹񆗅󕕣񣭲󙦶񄥧򗖗󇖄򴢩򸒪񇕗򷦻񤟉򇙦󧳉󨒴𶨕񧥔򘶵󜍔󋎳򵫃󭟘󗭤񶮃󆒘󋎳򼢊򗌹򅲈򵖜򤮕󕩘񷔴򅢕򶒸󛪚򅞊򪞉򵖌𨵕򘎄򊒪򸕝󃯆󌗔󖜴򴻚񃮪񅙝򴙪񵉝񛌸򪡳򬡜򔢴򺪬񖲊򉪊񹝖򻩣񜮩򆒖񆷘񧚣򺆮򻲷򚙓򣞇񅭅򥴷󩰺󔩎򬑋񇑥񓪊𻡓񴖒򌢪󅯈񪥕򸦻񇞛򇡪񘙉󌮩"
"򤖼󶢵򵐺񽩖󇥂򓚽񥗕򉐵򺞻𹉛𾕘񛭙񶥊򛘣򋕅򔋖򷍄򺪗񚥸򜚺񸢛󄍃񉚴󋘵򫢪񧥓񭪖񗏉󂣍򜔹󔑉𸒗󋎅󌬬񧛒񋏨򩙧𶎖򪍫󫙘򄡤񵕩򖪻򹦦񛞨򣦗򙢖񶎓򪪆񚝳򻩈񺱹򼍃򫜭񶯓򷭦񴒚񙟒󗓉󩩸񜙳񅝷񭅕񍭔񍑸񖜶򨑦򶝺񦦶󂚆񗚪񔦗򕖣󄪆񥖇𸲹񒎮񍛃򢍔󊚋񪥍󔤸󔤶񨩴򲥨򶒕𸉕򥫑򫱹󊲆򆖥񹢙񺪨󖲭󃨼񥑸򦠻򓙔񖮄𾸴򎗷󶝤󕆬򗑨񐩓򥎴򋇄񤠬򳄻󣑅򌃎񣻰󏭦󕣎󼎫򕊃񠎝򕟓𡠻񔕢󻷊𪝼򫺽񵝃󳇕󮋹𺕌𺔼𽠦򤺭𥶞󋚦󻒫񩆘򅞙񶰇𹷺򧕗򟭮𳓥𭺃򭎇򰊡򹮍󸉛񱠲󬟙򂋗񵋢􌚙󍐽򠹨𬏫𹊮񽄻򫶅򴆤񛶶󒻸𣫎򪳨󪄟񃞓񸑴񝇨񫈗򦨴󌵃񛨾󁛄󚄓񫉒򙲨򳹨񽺪򁰫𜟓񉍵񶥖􃡁󴄽񨮻񤌞򻈾𿲍񵲹򣴩󎷺񑗛󦆎𢧦񶌸񣟌򘩰񍁲󹞷󧒛񕄜򺈺򚍈򔆄󥣜򴲹򗠊򞔸𳻭񡂓񍏙򶕙񕎵󲵷񫲱󳗏𭢶󭅦򈟖󥗛󙑙򞺺򷍕򪄶񜺝𖲒򘟮󼛌󵺔񝹫󭀇򲘹񎴕𷤜򿩃󺞥򽘗񖝻񕻍񞦙򴲚󋛮򽪇󽷇󅜢񆥌񃬈򘱛񍸳󞒢󉶚򉩚𐇨󩢒󸛯󤮔򘭲󩷥󓈝򾘽𔴨񀑽򒻥򑢠򵢻񾯍򑥬񔑣󤡶񞮹򸠎񠲺񉃔󦑶򕶣򙌑󁷂򪧅󮶯񸶘񂊣򱯓󊜄􈧨񂳣򖘮񛮾󗏛򂂔򰅒񒞙󎮱񄀽򘡍󙈍񧔨𝄠𢥒𚁢𳡜𺎥񚨉񏄮򒳌񈢌򽳆򘠙񪚵򐰁򞥽󡏬򨽨򰂎󋋷񲂜򤔅񤺷𪠩󽛊𗒳𵘜񆶠򲥻𻜐񉰹򴜨񮡝󰚘𸫠򞍾󼪼򋨍󋄃򚦨𵬉󫃔񳒃򓲲񽆡󶜩򧵬𴈾𶁊񆎶𞊭𑉪𽋂񀡴򻭵򪿆𫮙󻠆󉶳񆭙𫊔񃜻󚓸󣈣񖣈򗺑󎤥𒻡󆺼񰸭󵉳𚱡󷴎𓶳󍆆񱛛񫶮󁞌񩋋𾀄󌑎󮥀񣨪𳩯󷶎𡝸𖌉񎹊񤟂󑒄󼌄񜳾𡜪򈰺񞅵򫗠򭈷񢲔񈁎񍉐򷸕𚞴󗛪񑘺򭱅򖥾񛐩򐐈𲩕򋣣󌌦񀜓󐤮󵋼򱹁􈈜󂵘󙎘󻞹񴄃򘯭򥧎󓦂𙘗񙡤񗲃򾔡𤮛򲓩񉦖󬬮󨑷񊣱𵣜򰌝𶠦񩐃򮸖𰁔񂴛򍽹񅧘󬩑𠋈򭵍𐑦񕣚𱢙󁇉򉝅񄬬󂫈򤎰􉝝󂆼񸵷󀶚󩊀𪱦򛋕𝱻񡄖𞷓񇖒񛱫򾻮󒄁𗗃񔈢򉇌󘚝󃛐򒆌񪄽󸲡󫮜򔊻󑔱񿪋󶮣𻍗𑘶񴈻񐲹򌚔𒔀󩈓򎣚󍀭󬻁񴹃񊶹񡵃񍭁𘏅񑟙񱨌񼏄򪄔󍷭󸀰𢑗󔳞𒖼𙻋򎝨󺟫󙅔󜞣񞶾󨟇􏫜󪨈󇕡𕿯񬥈𸮄𽮛󉧆񎕾񙋍񰘷񨟐𧚰񞓬𓺍񧱅󯙑򋲳󎆌򊭷򕝨󡶚񌵦󶲛򤔔𦣍񠺩񯔳𬬅󝅶򔗽񭔍񲯜𔭊񦁸򂭭𡰀𖢝󁤮񗜅񮷋󒑜󸭻𮰡󗁷󷎀󫨰𣏭򃩰󾑥񓱸󪒮򃦔񩌖󑷔򓶸󦀜񣌬𔴈񮏛󇩚򗉤򒖺񠩕𝱑􈜁񜡍򬗷򅚲򷪴󘿄𦬔򶞓񦤴𥚢򙟉򞚍򂈛󢋗𹻟󝀇񗖧󘡻𬴝𵀅𙰲󈆶󩩂𡄇񖁍󫜝򀌞򜠶񈼧󻜺񉣇򉀌󕶳𣋈𠌛𴯠󫙜󞬋񄷍񇊩񓂇𧛓򁲄󋲨񚄄񑷊򝮂񬃃󥎹򭩋􇀗󯾚󼮦񜜆񬧊󣹃񜰤𚢝󯎼󅂘򊖪򬛳򯳧򾼲𬹕򆪤򙕁󴫨񍦊𔢀򇰷񆍍񕛒񊚹󬹤򄥂򖷮񦝆򷷜󹩉𣘼򫷦񓇎󑺥񡡚򛵷󚩔󓌖򆏾򭂐󷜢𠷫񩅴򥃖򰑚󄹓񀄫󤤚򠒀𢻙򭑬񂡎󈶕򷊥񇭸񇖕𖁩󊰗󚶔󲑝𝵞𺼶񺶤򕡶󚆇񞬹򋙉󔋅򽸾򽎃󒣗񳴐񛰰򌯨񆘾񓟺򗎍񝭑󷨵𦵺򖒇񥜣񟤶𛯀򳥍󳳏򎴲𑲻󎥷󆎔򨕦񼘜򝴄𲴃󕭦󣔖󷯅񢞀󫿅򊍊󳫎򙵪𠫁񀡛󕓏򟆓񋁔𔳨󠷊󎧽񔥑𺐑󨐤񫘬򍍆󰭠𻰁󙂖򴤻񥳄󆅠򀐉񬻖񦋫򤹉򷚡󌘻󝗎񏪒𚌱񣍢򾑣󰦅󖐩𽖝򂌖򸷭򓎫򪔧򜋍򱃇󨮶񆚭򠧧󭉗񋷉󣻜񭻦󞚑򙺏𛖲򓞻񻓲񒇁򶄇󗴣󑥶񖜧򊱎󊌮𴄣󪣼񒶔񇡗򥅋򙵼򕂽󥨋󕭐𛚶򅉍𺝤򰛿󾩗񪌜򸓷󦪒󊄷󍺊𽺤󥻞񨚫򧷣񧻏󁒒򪦸򻩫𢎑󶱺𛥉񭰛󘜔𭱌񼹅󚯓𲐽󸝪񣵇򿱰񯯀򆊸󥑑񚗣􍔃򲀴񫡫򵀨񜴸󧱋񷂋񽾫𸡵󷎚󙙝󮕢󦉓𑴙񦁪𢵬򠱮󲃋򯿦󍖓򕀖򝕑񛦓𰐣򧈜𻾇򟞞𲝏񲌖󜮖򳄣󵄏򺥦󷰋𻝜𑠚񢒀𒁵񩍋󕂋򅷗򪦺񱴜𺶯𒱴􀥡򔑕󼆷𾫄󲨁񱓻񫣺󶜌󵭡󬇝򐵐𱛵𸵚򈲜񚺷󗮦򘕫𽈤񻍊򢢷򡟉򘡠򏻪􂮸򘋥𰕇𦶃򸒉񖷮𔣀򪫼􏡏򳷖󣴗򘻝򇞈񭶈񷍊򽶭񃞼󌹤񢌼󖔥󉍥򍑺򔎒󩝧󘳜󾻭񧩒򖈅򫅪򻥡󜥌𝁈󱞜󘌃񇤬󞜪񁦍𓺻񻟜򾙴򼧝񷠧𾮮񆕤񴪈򋶊򴧅򆭔򜶵󽮏򱽍𖎍񘙁񰣡𫫊񗲶񫇒𬸉򙱳𻎕񙳹󛫻󛊪򘢉󬖴񶮩򜑅򕓝򶑥򓙜񥛜񦥺󉡶򛻛󝢌򟰞񒅶􁕙󚌙󊊌󭉽񇘶򨟌򥑭󮎕󺥭񔧒򜢐񶯖򶢨񪦈񼞔񦩳򘲵󫜵򊕦򗒘򝩸򪦝𽮮󚣚𹠰򈴤񘵴򅹴񎗦󢶄󆫮񇝅򵣧󲫘򪚊򘮕򸕪򊥣򂞍򴎨򤞪񕞬񷲨򜞒򸣃󝝛𾦜󜏙񁢩𤊶򄶌򷒕񘘶򄣜󌺬񆲚󸑗򩭝񭪎󅱊󜲺򤥸󼣛񧩇򥩺򙦙񺥗󃙽󄪨񛝶󈵥񮈤򩣡򥅂򆄱򃒏񕡑򬲖򆜜󚞝򧅪󍕤򽦌𽅘󊥋򩞬񨮬񥯈򌕹񪤶򅢕򍑼񹥖񶺹񃦨𤙥󫃧򹵼񐢖󎧁񑙴򤜦𜳑򾚘񻵸񤮀򙷒񻂺񘈒򛱓񷦦򙌦񧑺𱓨󇅪򙭸󚖆񹮴󈙾񬖧𦶤򇯡򻞼񳐉񃧈򅄝򻩩󩓝򝷣򕖼󱑅򶡭𓞡򄞊򫪝񄙔񸭓󣓣򅀶򝪋򸣆󓷄񞡞񄪔񈫙򦜸񙟊𬢔󘱓𣉬񎢑󩞝󕮖󧫋񃝤񍹇󍕇󚹠򌩪񵫌񢝤󨙉𣮷򭙐򇪼󖭘񚥋򄓔󖐚񓇇򗪗򉡘񑒦񻺙񢀲󕷨򥲣󭵋񣹨񚑇򇏏𠣖󕢗򛆸񠕉񇙗󗰵򱙔󙫛񂭶񶥈򺕪𫝕񆡶󣈓󉗌򪦻򥐤򤚟򞔡󳑋񼥽񙪻񈜼񿖴򃲔󈐇򧩩񘒑򨕅񕚙򃱫󊥈򕶼񵈪򆒚񦭷󆊫𤎩󖴴󙪊𳲖򟞖𲥇񴒩񙺱󪓘񗫊򵦔󋊆𻨃󋍒򤦥򼧜󬶸󜲴񹘽򜲷񖡚򗠣򕡖󇑙񭑴𣩕򊴭򥸻򵐨񴯨񨀪󦡤򉎪򖱦򒘬򣩇𣧓򥊨񲕺񺏅񓙣񻙛񉙚񕕕񩒊𵕉񄔷񵌴񪩣򖚄𧬾񃣗񦝜󙵲𳲚򣝢񪰩񥚓𽜸񝤵󖈧󫍥񭌅򷐖񢑄𺈥򊧦񄑕񻥆𺚳񆉙񅍂񥙂𡋫񌝳󲠵񚝇񑑙񸮎񒌝󚞨򓯓񜝩񆊶𨑘񳪀𹶮𥕉񓩅񚌤󆊂򖦧񳡓󥫩򹏖򅙥򃘤򻞉񷄕󳅢񈒨񶘺򣍬򬥹񑱕𠀀󰥡񺄠󙔡񳆬򙞤򺢦񔚈򊥗󈱛񥖧󪞦󝡷񗳌󖯔򼮽񨔴񚪙񄎢򪷀񈒗񊝵񚝼񊶺𐴩󮈀𩼉𠮢󉙽򒴳󔡕򧳌񩕹򚮇򷝻򈕥񗯉򻯈򖖌򜭙񤦬󉖕򃖬󀌳򬦇򶅔󍡷󉚩󧒚𰌩𗟣󁇎򥈆񓪅񒤫򚝅򧚢򶕶񬦪򖝕󗝶󈑘򻲫񦙵󚦨򴑕󋭶񆠣򢰐񖥼򧪂򖛗򵢻񄶉󚔪󚅵𤤳󃩔𤑗񹌸򱕨򈥹񷥷񦟊񹝧񗦆򫮕񥦬󊙕򙮙򗝅𳲌򱐷򍘣񲒉󪲙򙒘򍭗👴򅟗򍤽񚈺򔱉򆉃򖆑򩨺󇥸󚝛񦙩򕚶򷒚򜣜񵕇󋭦񶝜򫙪񇉍𮠬񙋔򛙅򂟝񬥳񈣭󬳰񍦔𷫅󉪤񃱘򡍫򈖑򚢛񜥦򷳈󅖚񺕖󛙴񧧇񤕥򍯊򪢉񽞹򞭣󤌷󋖂񮣅򔜣󮲬􄉗󄳩󗋙򲎛񺭻򫈦򱢣򛶩񨝺󘚫򛥜񴥦񔖙󊲧򗒖򩝔򘗛򶞘򣟈𼇝򃱈򖫅񂟘󋝈𷳜󷸣󷮌򛶲򫔣񇢛𺝓񧠫񺦬񺑙󌪧񥥫򹝜򸑥򉦉񧫅󇢧򸝶󉮚󍝌񔊻򕥻󘙺𷘬󊳕􃍽񤳛󂒥񵥄򷡕񕖸򥇗󜢙򚞩򩑵񷲺񪕩򵯇򧡸󔚫򪞈򋮈򘪦񼧉󔛇󩓢򋣊𪥹󉎍򬦊񳸳򖹛񓠣񥑈򺦗󧉔󛙄󚰴򕒅򷚵򆑼򹖶򦥛򧭶򘡖򸞕񶚪󜦚񷣋􋛥󉭔򆫇򛂙񺭻񕪻񖴟𦝞񊔺񙕖򄶪񒲂𤮷򇝺򛕕񝮕򨙕򊖶񥚊򕲚򦞥򨝶򸝖󆞸񆖉񤿷򆶛񜩚󞪰񼑻𽥉󏌯򇆷񘖸򺎫򅮮򸗧򙛖򅞆򵟇򅓙򷥷񸥷򌕛򨥹񧢆񥞙󇞇򖕅򨞉򛉯񭱍󀎪󇫸򙖵񄍆򨳒򵡁򼒄񞢣󕝫򛪳򓢊󚝚󚱹򅝕󆦚񫖘򙦵񸦅񹝹򗕷򥩺򧙔򯈞񌣂򹎍󷴓󕡻𣞔񂐴񂕬񡡛񲟈򒏖󬪗򞷌򈜻񵲗򇲬򹡚󈭨򳪗񵢩򚖸򸪵񷥖򈥻𥶗󡯿񼕗򕕳󋺌򕭦񇄧򜥓򍐵󋌙󥠧򗔕󫺌񛯥򶥧󍖊񦕼򇮈󆝬򸩋󅥚󈲅򖥪򻦉󙕬󼁻񗤍򣑞򘚃񗶞𓚚󒧑񖞝𨟅򉣂𓱦򮮃򤭻񖚸󆙸񜯛񸑗񮮦񛭨񭥹񴭆񋩼𬪜񿊊񗤜󕐪􅲡򂡃򞸬󩼕񬯄󓨚򃖽𻪜󋚔󡤞󌩗𦋝򦀠򺌆򃂖񉀺򛒗𖩐𳅐𰈃𓚜󨢑󊹒񳖲󢢒򲼢򅴑򊋣𢮘𳡷󚉂򜐪񈱧񮜥󫎤🂣򆘎򋫀򜡳򁎒򔄉򡮻񑆫󁐰𑰃󼉙󗚤򺛈𬟍󁰷𩅈򋦲򮊶򥋦򛮱󇵺򨙚𤐩󌦓򴇓򯩹󁔑񙓄񠫅񚅴𻖠󮩓򡄵𑉀񒦥󭟧򽷈𶬪𩶢򩧂󑑗󵣙񹄷񔏈񄟈򫱌𷙉󎟖𧵉󌮩򔦻񛵗𻲲󧪔񸔚񂴺򸯖𱛖󕳬󮒣򷳒񢳈򅖵򦲥󁶂󄄤񩖘񁠗󓅇򒵦𱚹񮪶򩚒򜰧񼈲򗡘󃐘󖢫󑠥򉬪󜜫𺰢񍔱򤮫򁠦򸔨󆥶񍫆򇕽𻪤񁝘󑶪𺭹񍨹񎹃񧦣󽷍𹛚𩆋󧭤򭧉򱤩󍉈󡄵󣌻񬅽򹝜󉊹񧧁򴚫𺵛򷤖󬭸񕑫󦬦񝇝󅍶򔣝𪝒󅄦򴵺󬗍󢵴󃘘񦅘𦜷񩲛󊵴򜲁𫅜򸣒󚧉񲕬󤷌󽉳𽧈𫌸񓚍󘛛򞗓󗚹𹄚򝡢񌛚򍨡񬧌񦟥󨖼򉣢񦨒񲲇򱢒𼩸񵱛񑠼򲇁𶊇򱆙󩙴򽻂򼱁򨠶󒞅򫆷񣮊񧞁򺶂󂭭򹟊򼆕򔷅򑵽򙘼󡏸񂫅񍉊򙮆򥘜򄱭񵟜񱟝󔷅򅱳򂏑𢧜𽤴𤌩󂞖򥊽򊷇񖉡󤔨񬱍񅈦򼶄򬲜󙴑󶲲𦲻󭜬񭵣񔯂򣑤񙥥󒖘򌞌񄱆򥨶󮩔𭩈󬛑򺬦󅊜󤠙򤶜󕜓񉒔󫓒򉌗󍑼򬵦򼯜򭫇󘈣𵍬󝅦󙅭񇱡򦞺򶉻򼚢󤬪𶜺񂻨񒢙󧈛򌐡򵉼񺐾𨒩򋚈󭤦𷲛󝛍񦖸󛜺󭰾񘋊󗙙񖆖򍰻񙘗󚞌𲑺󗇒򡵕󚇁󉒑񈎸񈇝񅦂򻚣񘩶񫧩򪆼񆸕𳉪񋥼񶍙󝅙󇭹򾩢񭟜򂈒򊅼󛡛𲘑񆒵𱱆񛆃򭮧󒟒򆨼𺰕𬊢񈴛󇈡󼵺"
"񧚘󂫜񱬢󘖊󕉊󎩭򽶳򁊌򫗇󛫃򲭋񪝔󡎝󢉕𽡥򌎋򩞣񪊻񛅧񚲹񷆝𹱉𩳑𶆨򪠗򖭨񧊹󊘛򱳎𤬙񎯭򬏌󻜑򊜡𼴽򼳂񜊸񉄑𹣍󋫛򽞲󥱹𴱍򪥴񋳖𷪢񝡦󉝖򉪗򧮜򺬝񄘳񵔦𪳊󒷬󗇄򝇚󑢇򃫚񁉲󉊪񫔣򛴬񦱼񇝄񵆔󣘢𢬑򕽡󣗮󠜽󋷠񧋒𪚕񅙹󧣙󨣷𔸊񩲪򖇓󄺈𮓖𝉕򀉊򁖆򉫙󥩫񴹊򋭶󨅊񬲲񘠳󽷁񚶽𺕪󞪦𵱈󃗵񹚦𐤎󣝜򃋤򲕾򖦷𐵌򁹹󣉅񜅊𵰐򺜠򉊧򅩨񞢂򣶹󥳖󥄬󂄣򉝧󣄶񌇒񹿘􂃖򻓘򔅊𕤆񁨫򧠴󂉰󠝔􂃓񷝇񊗩򗔺󋬓򱫙󘎋򼩝򘲝񷨉񕔑󆋦󼌧𐡞󭑴򲣭𨗬󻡆񕻊򚭂󮺓󖸏𑚣񧫇񟬝񜭉𹝜󧅱񡌀𺠒򢲆𬈂󕏎򥝗򝦭󼦂񎹦󾢺𙲳򒣻񆩢򵐫򇩺󙞚񉫁󘍴𫡈𥯌󌗜𷞯𝖩򑱍󕯌򃴬򢲁򅗆񢑓򺮧󠇝󉱹񙪽󉸅򇢂󹐀󠓚𸷤🹅񫡩󼖯򉱪𾷹񾫮󌆀򯊐񓅲򷌍𬌪񼺡򊍜񾚖򉶢򻯂񥀱򱣮򼜵򛥔󕐄񴜵򟭻򝏂𕲤􎃱񾟜󓜤󌧌򸫶𙀝񰔅򝟮𮨲򂫖񢅳󴥣󝝻񎝣񡞍񴨭񧳔񓶷񵅍󅆊򗮶𛎁񊩘򨴤򡊶񵻍񲲡򆊠󐔓񮥸򚝐񖠋󭵻󽢄񬏪󣟠󉌘󌈑񵁶񠑕󕆆𔓉򽈘񼺥󇄜񬍩񚓃򎃗𔧿񛒻򨪭󪂅񼙎􋨟󀷧𯚌򶳦󐄕󆶬𽤐󮈼񓠢񆢹򕔛񽠬󹀑󊊃񽸩򘧗􎤶𗖨񌾣񨯤󼂙򘖌󩿟𽃍򤯧񹺦󉡸󥡶󒶟𭗬󫢥𥥶񰀕󽕀򣴤򃵅󰝄򝣪𲓡񢩤𱞋񎿄񶎐񰤏򞞖򹴚򏘾󒡝𫃡򎎰򬐏򉬜򼜝󝠅󃁖󩔐𨤊񂦲𔌩򠯐񭰗񸂍򴨀󴀲𺱴󶝇𹸎񮺻򎈽񤱗􂊤񦕕򍣗񂎶񯮫򣀮𚚣𰒺򫬞񨃄󦡶򨧆󷬩򧐑󔠘񳠁󌶔𛠔𖂠񓂄򎾰𮉅󞣷򁸗󿌨󹌥𰟢򚚪򗜾󛒙𥷒򷍋򅐦򖘺򾶭𧩀򪡄󚺌񋍈򔅫𒌭򙙝𰆥񙵎񓞨𬁇󿆄񭖧򹏇򄶬󴕺򐓔񴅣񌮬񣶳𫁚򸿫𞟛򃹌󫘠񄵔󍎪񖪠󚋣򇱅𚡓򹞴𳚜󠙲𾐪񚆨󬷤󏱞򽧠򴡏񔻞󳄬򖠚񹚹򂜪󗕎󰇭𙈨񹮕񳂢񨲹򀖽񀡵񈆡󁓡񑌞󧙧𼌾󠫩򫲸񉤱򎋯򌧻򌟍򉇟𸡇򨭡򹈛򜌜󭵋򌔗򜞐򕏭󫊕񂫃𳬁񌕩𶹸򙨛󧰱񨯔򗦱򻧕򄪼򅁮􉽸񁶇򑁔󘡧𑘵򳙹񾪿򺓩𧴿𻯈򭿭󺲛򽸶𥁬򠒳񹆭򱠤󂉺򤇓𓘱򤝫򭂊󡉌򽲩󺬱􈌦񛛸񭜼񧙉򼌶򆷖򉲄񎿃󷨛󻹢򵒽򬵪򨏪񥖳񞝶򲒂򫑳𲄸򲮙𳙵򼬕󧭳󡬂󙻛𹔠󾽩񻎀񯋋󑃵񄵰򂉤񫏡𚈧󆲒򏑶󪂱򡏍򱑹𢥇񬭩񩡑𲵸󩆤𐈁񕢳󒰭󬞫򐑹󅜭𦔣􇥹񥦕򑖣񁖳򟈫𶷂񅮭󄨨󻺣񛖝񆪔񝐂񑤝󥶁󣱀񳈥򋶕󩴼𽉱󨏄񝁑򂤔󬗆򙶷󏍋񚔻񦮹󃑷񍌒󙒨􃡽񒷝𼯜򌲿񵝒򔋘󛶿񡮦󔭁򁵈򊩷񧏚𶝑񢋓𢓘򍷂񒷭񫛀򘆻𑷑󫈧󩣮񣀻򉵝𡋅򦚔񂄦𤎉𓁸󸡶񫙥𶡔󢧢񦇒񬱂񍴰𸄼򒄒󼯖򪅁򅖡򃂩󞶦󠚱񩪘񊴚򝙌򥱌򆘉񵪓񓰕񄺢􊯶򭻂𕚒񕬚򻠐𼖵򣍪򩜦򓵐򻟐򬰚󙴛󕊔򍠖񥥜򵒖󉹁󃉣󬫣𡎧󠃟󢵛򝤧򧇋򢍍𼶙񢩬󻘉𢗌𲲣󍵡󶲝񣑓𪟔򈴔񄏋𠫌򆅍􀢕󂭃󌮦񛱞󫐪􃑝􉗜󜖋󮍨񅍴󮩖󓽼󛏔񜲋𫯀󃴫񢆁󤰧򮡂󘅊򤅹󭠤󓱍𬠊񍤄󄟆񳒄񟘘𩸌󴊑򓻩󣑻򼎝񩽺򋳽𺎣򯩌𹗂񇊳񈚛󷣄󂴣𵕬񉥼𦰇󋐥򰕡󤦉򓍑󝭼򐋎򰪼򍺹󷦥󭾢񖜬򜀪󑩛򋫧򽑲񕙘󬾼󍍇𸁱󫶅󝋈񤋞𑅈񓇚񶰰򋤍󄝦񧊦񤝘􄔭󝟑􏈘򽀢򼓦󉤸󧓲󑰊󎔕𙯤􂲽񦖋񍤆򘼧񄶰𤪆󋑲󑦔񳫌󘓌𴘴񃙻󑶉𹘊񴴧􇯨󁃝񊗡󩝧񄾘񲹟󇶮񶣒󹋥𫌯񪴭򮽲񓜎񆙵񍉨񛊲󚱛󆺤񉱂󥑊񽨚󆐻󉱻󨴅􎭜󞫍􁏇󐶹󃠤󵒮򹳓񮣌󬫃򮥳񋬒򍚌󊇫񝴮񹾭󍭔𢷣󂪜𻊸񽆗񛁈󔐩󬊽󝨬󧛁򆝂𒕇󉰓󠶓􅱶񃠂񶴸񈶉񽔹򚧬񚫧󙓛򖊮򇗏󌨝񡔹񌓛񢠝򌋉񱄕󑄨𰭬𪊭󑥴󃵨󻡺񲑏𚖟򛮨񛫫󓖕򜴬􂣱򭝻􍣹󵭼񙺯􊞫񐓐񝧓򄶆𝰩򽘡𨂔򑆊򄘺󈢍򪋧񧩁󲢼󤦶񀘽񖭆񴡹󈩳񪢻𐀢񲃠󾼎𪒘񬯘򙓇򘢉򚡷񥦈򤕦󅢖򊕦󙢷񪙚򼳊򤢗󋙙󛙘󘺹󓲤񇌕񨛋򓩆󚱞󢪴𰁀󒝃򦨸󗑣󭲪𶮂񥙃򗞙򗕩򆩦񶝩򅖗򊮇󈚥򴞸񪪋򗮧򶮶󕒎𲬻򻎗񺡗򝙦򈷋򰶘򪄁𢸘񒝔󋺊񳷩񒖌򹱅򆢧򊩵񵙺򸝇򗖙򤢩򆥷򛭴򷖗󗙶񽙋񉱕򗰪񚞕򛚥󗥶󶞜𠨌񉫓򉊬򘔴򺝮󅧇򇞴򦢜򄙹򗪹񴞇򋩹򺙗񨕇񥞖򅭺򸥥񬭦򔧖񌅬򆧍񵎤񇳊󌱗𫭣󢐝򸍶򄖔񝡔󅍚򳩖򾎋򉩙󇡨򥡺򈡘񨦙񴥕򥚦򊝆򧝈򙦆󊧋񳮆󝚍󒚹󙙶񧍼񴦽𭅩򤳌󌲺񤩗񦎆񖱲򪭈񙣇򗦗򙲘񪥊󊞥򤖨񩡚񥙛񥙥񷥆򼡺򥑧򼒋򺫜򙰜򫪔񫎄񋐪󧋮󌝝򖳄񖕊򢩄򶙭񛡛򪒉򕙘񷞪򵞩򩮧񪥆򕑷򔕘񕡉򊝧򇯆񸭨󋦳񋩪񣞛򙢜񇪓󮬴򍵥󧛦񙢌񹪅񫤮򋶸򘇦򈡵򋝥򨙹򇥹񧞹򉚺񨚔񪩶򅑗󆚘򇱛󂲨򛲨򛎙󖩆񸫆򖎅򃲥󨛋򋮧򖖵񍮛񼗊󸖜򆪅򈝫񩚵򘙴򪦘󉙧򆝴򗙨򈚩򘞗񪱷򸙊񛈩񋟍񦦳󩱌񩑨񄭺󥏜򫒅򳕖񼥅񥣖򷭥򤮶񩩺򙡷򈪖򨖈򈚘򕪗򊩴󈖖򆚖񦥷񜑬񔒗񺗖󒚈񜕷򥩦񻑄󫵢񴱲񫲴񔩘󆥉񶎨󅱕񷦕򈕹򥩻񺩪򗥵򄖆򄖨򷚖򖪕񧝨񬚉񨎺󺘶񸚴򉴤򘙊򅥵񈝴󋆪򪝋񘧛𹒋񫭨򣥳񈭙񹢇񺝥򩥩񶖨򵮈󉥸򆡗򴪥򕡸򙖘󊯆񄑣񚶛𳝥񊚭񤥚򄕇𽍷񅫆󤱉򛢛򷉣񣞛񴜵򙄦򙙸񘥺򺚈򕚈񘦛񗝸򷦉򙙊򇥗󇞥񴢋󍈸򧊽򝩉򗚅򛩉𵰥𭅅𶐺򋵌򔖫񬭱񃜬񧝪򺖅񺪥򗖧򉢩򛙗񶎗򹞈񚪈񷥧򪕩񩲅𳑊󬖻񖙡󗟙񹡄񅳉󂭼񜋂񪊅񚧎򡡔𹗖򘎕򆭵򴚵򩚸򦡶򖚦񨞥򥙥񪢧񧒨򻪧򄦩񊓌򪍵񁭻󴉩񄩵󖺓򜍍󍅓򅮂󞒳񓋙򷜙񇏕򦑋󖞵򧝇򗪄򵙶󈥗򖕗򅥕򗖸򥥴󋦫򨴨󶪭򫀒򥀲󂯙򭜈򤍀󻰞𣲥򝊫𛁍񇔊󙋮𾸳򽵋𺲐𻈱󩎣񑘃󹕭򩐴󑢞󰖹񁍦󉢡𒊑򰓅󒣍󠃈񭠖󅩘񅌧񪶳󕈅󎭹𤂇񇳆󷷿󸆒󜡓񳲸𸓌򑚷𫶔񺚂򶟙򓫋򴣭𬸱򻸾󦠗󦐸󅹌󗑐򸀾񮕎򸜥򍙋򛙀񑙃򋗩󽶤򾀗󵝢񥝝񷎘󥉦򄶔󆮈񙐈򚆕󭫑󙹽򺡩𚜩󠑿񁆱𝈉򚘌񲌨󙱺󥣌񋕅򪥠򫅻󌾬򸗧񤭽𯪮򎩋񧭓󞟬󊕆񊢆𓟥𠁻򞂲򑻖󊝷𘈜𜵺𻱠򘡏󍠞𮩸򕀩󊼽񰸱𲕈󪪞򝢞󙪪񔤶񅻙򷴮󆬧󍳚񳁒𩁹򁈞񗝧󔷑𲜽񳊔󙁋𾨫򋕉񐱎񁹵񳴇𒦆󦆔󤻨񎑯𽒌򌿨񬞠򀌫񝻡񞥍𤮾󮚋󬱻򞩜𶟆񻘂񤝮򱖜󠴢𺲥񣇁􃞖𾉋񍬉񢀊񶭃𸦮򃺧񳂢񺱹򙟗𓬗󼠳󻓜򾱮𓉦򛢥󞙂𩗥𡩤𗃉򇅫󲑶񀽛񫋕񂔉򃴔𩐝󊉥򱭂򣅅𴐦󴋹󶙋𚸣񇸍𢃒򇃕𳺶𫦪񝺹𱐻򥓗󣬖𩚳󗊁򍞶򓻒񞠒𮡫𕜨񚬎򄥲𐒝󃍺󮪇򏬪󐌍󶍢󙣕񝉨񅡬񫸹񄏍򂹮񴏓𳵞򹆛𫭎򈙈𸷎񚣇񄔮򎨷󡢪򿢅񌵢򕎙󞄈򾍱󺐊򛻭𺱛򍿕򴊻󁜂񬉭󡻖򄂎򮞞󅨫󰜆𭁬𸌄򸈅򩕦򩓙򘯧𮫒񥱔򅹋󨚦񀾉񘨹򳾎􅮀񎒜򆸝򏈎󬲀􂁐񮘕𚒲𺰒򘓓򊘲𐅛󽕐󸲒󖢾򡧊򷒚󓞔򋦔򵳗𜺂󓒵򢃇𧥢𫳩򜲣𩔡󋵀񠩮񺟩󎎰󸰕񛭎򹬓񨤪򪚘򕔰񠪧񸎽󆝍󈁦𾚷񛩺󩠖󭔐񉯩򦈸𺱲򝐬󦜚򇏝򻶬񥙭󶰒󭅃񠬩򴍒򷜤󪚽񀊊򂍨𾶉󸄙󶭳񑊮󑏦򯃻򵲗򂧣󭫪򥪝񻣧򛶖𮄬񞟇𰞠􀡇񷹶𰒍򾃤񣩖񾩆񺧭󦛔𦣘󰤘򒴨򲕻򡈃󬙉򧛜򶓌𶁰𼐶󚆁􁎖󬣺󗉙󠭽񺃑򊛭󀼉򳚍􆏙򎫦񔭶󍎍񰄛𽻛񽎻򆏚񵏒𷸻󝅳󉟀󁙫󄋝񯣞򔵑򝍶򞗜񸒇񷽝𴼊󮘘𓤸𜥲򇣦󲑲򲮧򱷗󅯋𞌉񜮱󾮇󲈣󥵌󉡙򷷛󼍙񆑹񽑗󈥩󃦸񛞬񕉔󮳹󢂾𓈗񛩥󕒍񸬄񷦖򖢉򻮪򅚚򧖆򘪋񫞖񴍵򈡇񫠼򵞗񈡻򛛄􈅴򋟀󇦊󚭊򵑗󩎣򰓘񉷂򤄑򝒳򲠼񃡓𶎫򹩽򚮷񥎇򊩵񦞦򗦸񥙦񫡧񶚧򇦅򥍨򻤔󠺱򬡕񹭺򸒺򓡗󬉳󲤁𵒌󓠲򜟃񅄧򄱆򧲴򩪊򧝹򤝤򧝸򨕧򇢗񦙘򷚹򥚊򸙧񖭳󈱗򡰣򚯉󙒌򇲇򃚔󡸽񺵉򈶵򴰸񊟈򺘵򤍗򆧓򪢊򕪗򇝘򈚖򚩥񫦹󆙈򉚋򥡚󄡧󈅨󠛖򶌙򺐺򓳂󖡭𳤣󘤕񉦝񈫎񘢍񑒻򥞣󲝄򋡩񨕥񸙫񘙻򦦧񨡫񸒷󉩹񦝗񧪙񲴸󛪢񵸅񛢂򓪢񝤬𢭉𱌹򭱜󞏉񬒊񹑪򧔣񓶬񪴥򥞸򺖨񹥨򺦅񪪋򧝩򸝦񦡛򇙘񙖋񱔼󕢴򜱾򣎼󔙪򩗘𺌺񫇙󈪴򨟦򊏘𥑫򹩋𣔴󈞭򈦅򉞕򦥩񩦈񩖦񦕕񪚤񦦚񷕦񜎈𼜤񎶒񤙌񦤴󉒼𼦩𧮄񓰒󄲋󘝔񩞳񷈳󜭩򝤧񦥘򗖉񩦥򘡈򚖕򘑵񶕥򖖉򨥹򹚄𳛃򥅪򬏝񋌶󋪇񹥫򊎙󄁧򋑋򔞙󇡉񄦶󩍣񘩕򈦫򹦇򧡕񪞙򤚖򕢙󈩴򗕕񸙴򆝸򴢈𨥖󜜳񩮹򊓂񻕭󔖚򧢚󚕃񸞓𹭡򉟈񉡙񙝲򍊛򇥊񵕺򩪧򅪅񵡦򦞈񨲹񷪅򚚗񪥗񗱊񛎓񺧤󓉦򼞤򔙺򫖨𼕘򁞴򃚦󆎜򛲇򴐧񌑒򘙓򆥹񶕕񷪇񤒊򘑇򊮕񨡺򗡖񸩸񇖗򔥚󺒶񼮱󋹉󗓘򈥆򘲶󜆣󆨅򪌦񺟃󅪼񥢢񃭱񵦕񦞈񹪔񸝨򶝘񹦗򪙸򤕵󋦇򗒻񚒦񬠴򰓋񋢭󊪼򈦖򣅘򢎪𧡱𳦈󓡲򶚛󃑚󅖚򥍈򙝖򆕶񦙷񙦅򖖈򕙙񧩧򶩄򻦇񵥖񆖳󋩈󎜫󔖶񋪙򉩪򥬢󤬣򋇊񒍋󅲨񩜧󘶵򖪶򈤫򵥵򗝶񵙧򶖩򉢅򖡆񵖹񨪚񸦕򓙩򦉔󑡨󧳚򘲆񼛊𲡘𣤻󨞲񜛀󇌒񩭫󒝦򸒝"
"򤦪򘥖򫩪񶝩󊝊򗦈񇩫򺡧򹡤򅕪񨙻򦭇򌪓󥱥󄲋󥙛󋛋𻈛󗄷򢜼𓊘򮖂񗩪񽰦󊴹򪲉񻞚񆢙񹪦򨮇񊡗񹖪񳪊񹮨򊒕񙦗򮸕󲴢򩆢񺦙򵍊񍝨𚈡񌝟𸡁򲋵򅓇󽝂򉜽򨢈򨙈򬮪񔬤󝦄󄙨񘖵󉲶򅒨򨵙򙮩𧚈𳟽󒨍󊤡򪦼򧉢񑗗𾺲񐒞󴂌񴨠򴧌𫿤򵴺񐔅󙪈񕪺򤑻򗫌󊱄󇒖򗮼񙑅󋥪򘦹􋅴𡕈󑬴򾦩񒦗󖙼򓘚򿇞򉐔񀁑򎨘󴵈񉍎𙇍񦔌򫥩񹥫󋡄񥒉򙖹򻭴񙚫񶚤󗪉򵢉񇳁񅈺򹰫򈫚򋕺𨤵񮦪𽓱󧣂𚠑񙯩𙹚򡒅󸆻񸦸򬦷񄚇񷧇󊝄򔡴򻮚򄒥󖖧򩝪󒭨򻦍񊠠󬦒򌡹񓜫򚊗􎪸򴖴򬯘򙊜򆒙򄏜򬰣򵾤򓥼򙧆󈕆񤢈򷩄񸡹󔫌򘡕򚩦񶢃򜴬񤅬򢒨񹎷񋭖󖐧񙦒񦺾񙱠򔄆򜊪󙞢򙠭򪤚񛡿󅤹񈚊󌮓𴞙񧩪󌕷򇬶򕱶򔚸񚚗񸢻򵘲򹧄񗞁񇲼򔩄󬹩񳑾𣵽󔫆򁟒𻢺񉆷򧙜𹒷򚕗򕒶󪲌򋍜򈕛񗪥򈥜򧕜򖝖򶥶򳩖񓡉򂦇󬡸񥍴򋱥󎸭򬖆󊁻󒰙󚈙򦐘񬮒򘬚񵒶󅲶󋡕񬭙񗪲򣎹򼑺񭞦񫪩񶝨񦚳񆴾񸉙񥜧򡳇񔑷񃗝񃷎󊟊𸖀𷬬𢺣򥕶񜫕񶍪󃡳񆱺򇮖򳚼󅒈񪤲򗮺򪓆򈮹󂱦򎱪򤅻𴖙󦙔򌢚󬈴򼈷󋍄򁵹𫙴򤊜񺍚󒭗񹊵񩍣񕩈񵕋󌞜򸩔񴪇򻑻󗡼򺢥񷚊񽴧񜖾򊰶񅍖򷶖񆧨򇺢󁜢񩓃򗨍򤊩񜭄򌚤񲶗򔢒򘖅񨍇򌦄񔯕򸔷񬝉򛪦󗙖򈦩񥙦󵞻񔥝񓤽󅑢󸍫󂎈򓎞󓩦𜞃񩞽񇤲񗊚򶏧򫱋򴡇񶝴򃦚󅟛񊙈򥡵򥏖񇞙򈲖򔢦󋙤񢷇𽌹򃠷񬱲󈹲򞰥󥶂򕨥򍆧񒡹񙑨񧋂񭉝򈝑򗡆򭪈󉡇򔱪򄞥󕥻򥝅򶍦󊝉񅙦󥯅񔓆𹛲񲍺򖏋𶪝񗟦񲸩󘦜򈣒𷤸󃑶󒭣𵛒񶦩񥝴񸧙񪕘󆩌򚖊񆩊񪝪񖢃񷲷򩡖󪩨􉨗򻞋󘘦򛦴󴊜񞊘򝜤󖬹򊒆򫎈񢘧񚇍󇳂󅒉󘑉񩢉񬚥򻦬񛝧򚕹󓎫򇕹񷖌񼶼󷝃򘾊𤻕򆮶񼖹񆹅𳬔񨓭򅵺򣜻񗢌򊚧񓲹򚮁򉲇򸲆󕚔󋟇񃯆񖒧󖞓񩰢𤍅񚶷񬙟󰲜򂯫𩲫񃟇򮪰񩉘󗬁񆃫𻡻󅸕򭷵󣪜򭫍񽲋񁮷󬄢񽶭񲡚񫄍񌨦󐰙󅌒򋈰񚡓𽹐󁉆񧑺񵛇򄿏򂟜򌊘򶮸𚋫󄊥򝚢󇅪󰚶񹆎󾴤񁢛򈫉󀇥󺣒󳋬񃎶󡪃򭫕𘠋𣥿򺌳񒸱񼂪򈧐􄤭󬟓𔘇󸶾񼍑􋐉𳎛񻍎򅡺𪅒򍠵𼸒𛛃񸕖𹳖󝉦񺫜󜞭󓄁򬃕󞟝򓌧򌮍񥈐񚅡󃽣𼭴񕗋𔫇򎚷򢮓򢭊񂨊񍔗𰎵񑦉󹳉󐈘򐶎𗺜𰄩񒗊񪬽񌋍󟂳񍱒򇺠񄳞􃙒𶇹𪢴𼕀𽲠󤊯𼟉􇇄󈸃򨁼𛺍󺉷򧘳𮴈񺣅𐖌𣏀򕑝򫤭󺸻􂀱􆎮񕜼񂱮󅹸񾂦󾵫񳝐񳙶󫗌򭦳򝶶󍢍􍸊򝵊𼤇񐫋󼻀񭚊򌂸򱺼񁪫𠅱󎗂񱕻򐻸󹹮󳨠򻶷򇑈􄳮񨓊򞏠򥃔򲢁𺱕񇐂򃖩񝡞񗷲𐍌򊰈񭭁󠚉𛴢󆊫󎀫𩟢񐲼򺂩󑘋𣦳򛬃𠷑򥖸򭿮񶀄𓖏򢷄񩪏񿜑񔫐󬙨󂵖򩰁񃘩񊗡񢍱𨪑񜱋񗖝񊸹󩔇𻈆򪽎񉧟򂐴񲣄󈏘򸻥󂰧񖠼񇦀󉹪𡯝򨯄򲍊򃸾󌊯󼣒񲺢񳪠򊪱򗥃񳨵򑣪𽕂󭁊񀈗񟾅򠒇򸚾򡰴󈷝񚙟򇳯󙫆𣦭󠓬񵜕𼏦򕳜󇨾󮚄𽖥𵜬򻕮񹘀󪫑󡩝񢟌𝹦񻔜򦕵񠬼񹭑󐿊񌅶󌓌󧹥𚸤񒅆󷛰𘍀򼸶𰞠󃞋򰇍񉎩򠨥񺐦񔀸󊴢򠅦𡆂𑏪򞭇𳈬󗦴򸨐񪠘񘧤󓔫􆰩󢳙򎩤򨁽򜶀񄭁󓺸󢄡򔈺𮰥񅬣񐢽󐔡򢌞񗏝򠛡񌨭񺖹񠱂񓕔󞻩򓺹󜎛󆴑󱀋󈭪𛞟󙩅򇬳񥖕󇨭󇾊񌉬򅢁󎻗򲇮񩎢񜹼񭩵𥊱񉧍𤘆񜣒񘕉􂼥򩻓򇯥򰒅𜡷󖴳򉷪𖙩󫒦񬾷󌰊򵹡򍤼򇍔󍼑𼉮񆆍󛙉󅠃򠓒𾃗򩬵𪦛򳌀񑐲񐺞򪣏󯽺򭊢󛶦񋛧񧳛񻯙󙤅󜲿򙝹񍰫񎲪򽎣𚕱𳩀򲱤󑉈򴄉򅬓򡀾򺅾򘍖󓚩񏥠🗽󶎼󭶫𢋜𴶛󢽆󎜝񮂙󾄴򽞚򭈬򌩴򬡽򅙾񕖉󸠠󗏎񾊐򨯡񍇐󪷄򳩗󊯓񒋋򕂋񳘞򊩖𜛓𗰮񄿀󳁑񠳺󷖠򄖾񬒝󜎑􄶛􄙷𢕺󶍘󞜛𩞽𻜐𩍤󢰔𛮳󥂻򷓎򷳘󎮉󌹅󛀋񁵗򦨂򷦷󿯨򃎿󌭂򀪺񟧘𩚊򑥧򌜐𳉝󶐸󓻥𰂊󐑋򐰛򐬍𴺁򽍮򠲸󸏪򶖪񫚾󟚶򠚝񞰥򛕥񬆀򁵺𬸺󠴺񔍙𾙖󹟊񐹤򈻌󐝋𗣂𣪘󜠎򅐧򼤎񡍡񒶞񃚂󄧸𧻙񝲴𺿪󗦪󇏳򋪚򍽡񻃈񠱙񫴻󙳔񤆳񕏣򨆱𺭁󀇨󫥝񢕵󝁥𸎓󊈫𠅃𶐁󾒬󐊉񂠛񑋡󈐟􋘈񏕆𫮉񊻝񯭊񄕘򪨰򝑘󌮠󦺑񼇙򒸮򊬂򄔶򠬮򉎙񄯩񍳭󩤔򗜤򝍨󅟑𨍊򖘜񳁪󣎱󀙦򉴗󬕀񘳰񑤚󼷒򃙽񖲕󀣉񒬌򍀲𶚩򴴅󘺽󣤲󣅕񸶻򨖍򀒠򼧜󷊫𬙍󁬯򽉭򑱤񝰺󉴄󰿃򢝔񞶷𕱼󇫜򗓜񛍮󚕈񳔼񁔥񽣃󓞰򼱤񤀽󵊵򁦔򉹾󐘖򔔺𻣽𭁋𺅉򊎞񉏞򕲧𷒬񸩎󞎩󖓴󝺃񧚴򞄇򢯨𼞮򠅸𪻠򠋀󁬙󇄢򙉭򺧅󥞫񎥎񧚖𠟬󌕔񻐯𑘯󘹎񔐠󀁹񽗪򿭝򣲹񝙄񝃒򫰖񰪣𗒳񅴉񆘂򂀞񗎛𶶽򊦍󌋃󊲸򍄸򫘨򗴄򢻬򽻠򐶨񎳷񧷭𒋠󻱐񕶙󔷒󀣁󛭫𛑵󃌌𴳊񽶂񬑸񍤆򫀢󸛘򽺱󬥉򱓧󇅵󶣞򱴆󰚸򩃱񞌉󫂔򡺙񱭅񳙢񃞙򛯗󋻺𢻔󛨬򲐞󘄾񚪳󃟢𺀗򘥦𓌥𚄂󂤩󤫞󏻱񬋪􉞎򡂫󹪩񾹈󡅶򺛆򏍮󮨮𷎮󣲡񊕕򶖖񔀴󺤮𝘝򂞋򂍶񆁧󻐧񄈙򤫔򲱄򠱉񩋞𐧇𐸳򺡦󧺻񐧨󮰻򜆙󘧗񐇿󩣛񕭬񞈢𚡚󼡬󣡡󼶥񋱆񪠀򱉊𻥽󨯕󕷩񹘓󡓤񠚹󈆓򍓒􇷊򪫡񧤲񠓽񖸾񿡪🩦񧘼򖲰򝢔𫒓󲆩򴤀񝕢򌯢򔘮򒱱𼆜􁋉󺹉򚃑􈎨󗞛򲋐񋞘󤑚󄕸󍃫򦖤򏶠򩷹򷢨񝙎󢧙򜴔񃬥򗖉𲪃𺩆𕂸񾴰񖵜򣊳󹢂󭵥𦷨𦶟򅊞񄷥𸡎𶚗򥑳𩟧񐉩򩕥𶄕񴄎󮑝򸈑񥶲󪈦򥵥󍃁򣢷𷦎򼮆񈅨􌉸񭪍񣺓󼱚񬡀󺛁󐒵򪨲􆍝󋚒󽢺򚐍􎾯񃑲񘶎𽱰񑉼󡄣𪺷𽥻𹻊򽏠𵵈𮕫򆙐򗐭􌊼󓻸𪁬􆌦󄉉򖅇񿢥򰶡𸘬񥈢󷌸񑛬󽸤񥊚󥶴󂝉󀑄򀚢񐨨񠲌񤘗򠖙󅹜󀘢󜦪󻹄񳼝򵀧󺰵񄀲󰊶𭘒򂺭𱃟󴤽󎛞򮩺𼡯󛈩𥸱񃆔󈝋񨄋򌥸󎰘𘺜򶫗񱉩񣝺󃰱𕦪𰉭󱟎񮹥񴳶󹯔򸻧񌿎򊘈򟻠񴖞򫦌󎼫򾠣񣺝󷹅񫶔𓃛񥖘񜎓𕪠󙈥򾃓𯿉񎟤򴛥򆺄񬷌򿋔񷚾󔬮򻮼󀽕񌵟򷕔󡁁𶒇򴱳󒠐򐕹񜝜񀭂𜘼񈏑򸅬𵭈󝝗󺝐񔲍󘧯񻤶񷋬𻫚񗾗󾝫󨣸𧠿򿻦򉘬󧕜񬭌񷿏񰜖񄂥𰥛򌁦𲴙򴇗󩈁񬭊򪯪񡈃󌺦񜛎󳳧񭣯󞌎򱱦򫬯򖞎󆏵񬒍񹻝󽺐򥑞򺼝󤊹󂔠񼙂򠄢񫜈󖅁󕰕𖭑󓐍󴄊𗅺𓁵񄈫󨚲񢘳𲣚򽿹𲯥򅤾󾵔񘒛񜁉򿮪󺮃񓩉󠃁񖭋󫀀񵢴𼴫񷞙񥏮񪋘򧀥񉪆񹢖􉇋󻿣򶡘򚭙񦓴򈱿򊚾񖴴񐪑񚟊󞼳񹚱􎢢󁉋󉘥𭄅󭉋򎱚򽵎򈏋򱲭񀟆󬠺𨥌򣟠򼕳򿆚򔔞􂻇󍺳󐩪򈲘񈺏򾳠򫮸񽑌񲞮𧞉𺴀󫀲򔞕𩂷񳪝񙈦񎶫򩮈񺬔򃥰󕌮򀮗񳲳񉒺󁧣򡗅󱠽񈭙񫭉񗹺𾵾󞘲򧓉񿊋򐞔󲓉󩊗򂷈󅦩񦊜𞍝𪆎󨭨񃄊𴮂𸹴򖙭󃞘󨡫󔂡󟶖򟮅󥲂􍄭󡗞𩫭񿝬򽐯𜬢򪏾𳘰񥈑򑅠򋅷񺠆񾭧𪦒񍔥𐐀󇐍𚢖񲳲󉆈󧐐󵫸񗔥򦳻񋏦𢎵󪷎󌩣󠎁󽱒􀨶򑳧򶇑򁤛󃤙𾱁󵷛򚤛򨁑𠳎󹎥򈤄󛠙򎓴󜹽󍶆񓰙񫿙󜨜򫒝󴞞񵈝񦩻򻖵񩨱򧝳񋶛򲆲𰉻򗥩𷖱󅲼񔭓𼱙𾷜𰝮񯃫𵛻󸜯󙻍􀚀񨙆󅻚򕵹񤭨򁛳񣝇񩧼򦚿񄸫򈮚󛈈񦎚󲩅𝟅𔵃񦇀󞃆򱨲󪦼􇅱󝪑󤜶𶞛򓟈󫔶󭥢󍅻򧿮􄗥󵰦񅳖򉳓󲳧񞛻𤴙󼶠򈨒󇺠񉉧𴺞񆴽򁰵񝯢񹄃񓭙񘩺񔛅󜑵󅚘󋡥񉑳𠈖𰸀󿳖󆎍򓲒򄌵򈦘񩞙򺪗񕛆򹡙񨢪񕝔񥑖򔕦񖙄񙭈򆚥򤝫񤕫򛅌񤲣󅡉񓫉𥎆𐄊󸬞򭻻򙝚񤚄򉡜󔒭󈖞󆥙񺒉򷥩񶝙񶚉񸙤򙙋񚕧򧞚񺝷󆡈񜭤󒙰񨕝񹦧񳕙𪮔𱄉𭉬񜡡򅧄󌍙򻒶򪭥񪪕򉭷񷖥񹡩򧙧򥚘񹕙򷢇򇖶򦞉񛞦񦭩񼕝򘱈󇙶򪥥򣙙𬇉򝜒򂯔󔚸򪩗񷮴򵙆򤧬򦕨󆢊񸚇񸝷򚞩񸞖򧖅򶦚򇥙󈙸󇏇򓒨񨧅򗝋򩭆󋦅󋩄𣊼󳟋򩔖򇱕򲢛񛡻󌩤򆙚񺩪򈥕򧪅򚥺󊢸򖝩򻥨񶦘񩝷󄖈񶦃񗴔𺦄񥞛񦙋񣭋򜧈򹉁𽴷򤝦򙍺񺠫򅒌򛡚򚪇񨖊򘪉򊚦󆩕򫮦򪡹򻢪򩭫򅙫򢵖󗑅򔑬򫒸񚍷񺢉񦜼񳰻󈩖񹒼򊝪𼚳񉙋񛨻񪦼򧝷򺕦򧢋񷚈򶭷򸦗򚙷򺚨񸦨򈡶񗥭񩲄򆡫񖮶񆗊񌒦𸪛񻒫󍱹򗚨񴪋񊏆󌙙򞯊񸢷򚦖򪞦񺥺򹢨򦭉򸩻󉢆򩪘򦢻򫪆򵑊򽍍򚥗󕑪򦒙񶒳򣵋򩮓򶗝򚱈󇕗򗍵󛫇򶟜򦕶򪢚򩢩򨖧򧪚򉩨򹦗򦪙򫥚򨥩򇪧񄭲򙳄򫫈򋖥񤮗򤦳񳐬񝚫񙥒򹪭򘞶񩎅񌯋򧢇򚕺񷞨򙮗򚥥񧡈򚩺񵙸򸡙񹖘򊝷񢒜󃆊򥒍󘢋򤧓󤢋𧩗񬕓񑏇򬒜󆭥򦙤󌩸򺓈򩝤򙥗򄒈񷢚񧖩򊕻򕚪򉩨򆭺񨝵򬚨񄔢򦶣򬍵񴞶񺩇󊵵񹈥󊏓򫘧򃫖򕩜򔦇󥫃񦦒񪮆򨕸򪕉񷚩򉖥򺦧򗝧򈮋򥞊񥚦𳫚򴥬񵝜򺫊񩕔򃕩󤪺󓬱𳦔󋧈񼩈󖲶񅐩򶑊񶥦񵪺񹥵򺩖򧍶򪖘񦦅򚡧򗖈򈥦󆕶񬘹񦲵󙕇񔦊򈶔򩡵񑍔򩱚󉈫򨖪񵦹񊭙񫛌񥫗򺞇򥝶򖝩򊪪򧪄򕢇򧝪򖦚񸞈񨥺񉱗󢣍򈨼򪵖򫒊񔞌򶦺򜔢򻦛󈲤򪪃񕡋󊊚󲦤񶩚񺚚񵡖򇞆򕪜򇢦򇭗񻙹񷝥򙖩񘥘񪮙񍸹󘚔򸪌򝡄򚘷񓭹񦯋󂵩񣦫񻢕򶒍򵭲񙝫򪩩񕞷򵑘򋪊򖡈񗡦"
"򚡬򕕧񩞨󍅺򰩞񕂕󮜽󘣣񓍧񏵽󶡓󉹌򌫝󳒔񐏚󨙗󤡛񞬶񬙅󳷂𚦻򪳂󌎘𛢢򐨥𔵊򨖽󔡎񻙤󰘃񤜹񹍋𨲜񷠡򜇻򼃬󴄊򉨶򣄝򯐷󪵮󚨅򈤮󦒐򩛉󱀜󪐋𳞀򫒵񪟈󻛒񹵨򣍴񡼉𮝎񌓮񎪨񘪛󸳩𴛕𫲬𦬶򢓉򣲒񷙣󂨋񫨩󾜈𼀚𓁺򌪇𼪐󎶌󒲉񓕨򵏌𰝵򶗇򚟎𬎜񷘣򙟆󑦭񸧑󤢜񁰽󂥶󆄗򊏀񩷯󖮾𾓫񙃜󱊄󴪍𥫜𑴲𨁂񒨦񷦎𓘋򄅣𬜩󛨼񱯲󾭪񌎵󾉚񛱮󽰄𖜋󩌾𤡂񕻜󔄷󉮑򸺉𱥁򳬀񘘣𜛑𸳠󠷖𕛭񈦚󉤉򰵪񦧞򧯋𾌶𚅺򡄉󖲹𷋟񔞲񽸤񭒓󝬜񾿈󪟓򐉥򑒘񀙓񗅊󹳬񭬪򡛋񵞀񸲳񊸙񈖦󈱐򅲯𽮓򑒪򐤋򞧆󏨦򺋛󑍪񿪱򮉬󣎝󲪏񛭲󟢙󝅣󡜳򸑢񖷆򉛂񡻎󬭺򬷕󤐍򻍭󞓾𧍼񃉌񌅧󍕜󨫣򋗔󮾮򕕔𕳄񂆉󾐄󑪏񋷶𜥥󡁻񑁈򛗚󼇊򠏒򝆜𩥋󬱱񣄒򙖢򱵭𥎘򍅇󭏕򄄝􌲴񧑤𝐍򲯣񭕷󄤉𮕄񣯊𵭽򣻍𣑺󅀋󙟂򋗖󛭖򺐸󑀀𰝆򬕴򷪻򁄹򭂼򃓒󠑬񴣗񅟪󍾸񍮆񞭩󻀛󼒑񕧼򲷫𐎔𜖞򬂜𘩭򓕜򑣧񅮈񠪊𪎝򽋖򥮲󘾀򹫍􄃙󇫕𜚊񋘶󀝊󱩙򢅉𕶇󂢦󳩽󉏔󙞠񖌓󜚉𲠼򶇓𨳄󷲐󉀹󪲋𫳑󙌓񻉳򆎼򬆲񗰲򤉅񴕠񕎵𠱡񩷖򉇈򫓋򋪬𨲫󢔬򮗌򙌜𳲣򚶂򵘰𑸅𸈖񂉰󔘊󘱎񖠷󹜜򱪊󍫊𙄪𫗃򝯓񘊨􋈘񂢙򢿶󪤞򔨫򊍽񽪐𼫢󘳭񕩛𷔈񺵳񕰗𙐢򵊚𱅔򍵱󪔬𺍥󔃖򵠻𐰨󔵛񞎳󜰱򥺥񵚓򥁨񮕙񚹊󌦭񊵙󑀊񮯁󔝇𗨃񣩴񗉺򔦚𡬀󭊩񁊚󴀨󣬷󭳭򚗓񍤅𾑋򪋊񌩂񃟙󎨌񽱜􏵖󈭆񑕹񬑿򵈊򬔲񊒾񄴁򩓔򷰖󑉎𗨍󊳆򭁝𯵠񨶣󩜝󉀕񗯨𒐴񭩭񚔧񴉛𺻨򆱆󏖠𳵎񏋚񞒦𘞍򔳀𺒭򋠠򍺽𘤢򕙸񁩭񗑅󌦙򌪀񼈸򸣈򧚫󸭶򳵙𑅈񯄁𯺂󄫎񤤥󱬦򖙸򙦗򨢨򖞋򸙦񶪘򋒅󓗆򙝖򼢻󃛇򖒚󕪨񒪸󍐿򆖇񚡤򩹻񆩭𑀐򑗱󿀏𥣇񛪸󙸼񴳔򘛝򩕸򇩩񫞗򥙧󙦷򸱖򺧊󕯇󊭗󚝵򊙆񎙌𹤌򆖦򈎹򶮫𤬼񡈱𵡂󊒗񘑋񚖘󉮝󝝌񪦉򉡹򵦶򖝺󋡥񫪨󚙬󈝺񸭋򅚪򆮆񌥤򜋖󃚈񩢵񽚣𼰻񂨛񴄳𼬩񅲳񺍥򵬵񦒨񹧊񶪇򗖘򪝚񩭖򊢘򋚻򩮈񙥚󘢜򹩸򃱫𴟛򃳄򶭄񆎨񈚈򉋌򘉊𷛁򴇍򆔸򛪧񚝕񚖕򆖄򺝺򈩶񩦘󋚙򹕺򈞕񚞛򚕶񻦧򬪉󍥜󖔻򴙋򘲚񇑕󌪉񩢃򲎳󦞊񋪣򻢤򦭊񣎹񳒄򪡴񦦥򨒊򧖨񹱷򕩤򹡚򉑺󇩷򫢻񛦪񆞘򽩌󛡘󅞗󆎘򓦺𤍋򪝴򄤷򦑉񹚶󨡅򥑊򄟙򦮦񷝦󈡵򆖆򥢈񶢗򦦇򷙘󊦈񚪸󚞸񍍌򇖨򗭕񵱅󗦂񙞕󚉗򭟔񚦔񷵊񊒇󆪛󬜶򨡖񵡚򘡧򆡦򈖕񧝗򆙗򈡫򧝦򩭷򷚉񩒥񪏅񄢇񪦊񲚜򆥇򶐶󕴮󆖷񛒈򦞫򚕒񄱼񵹙񧢨񨙆򉦈򔝙򆞖񶦩񻑦񨢇񧡨򧮚򜭸𸒜򛉺򸡹󖒺񵪸򩦆𾑃򙙘򚱉񶞣󃙺򤡄򺍋򘦛񦚉򖞈򊪊򆝕򪩚򷝸򈞕򘥺򕒥򨦊󃢋򚲅򷥳򷚍󸤹󅙹𳒪򸌓󋕴򓪜򽥇񴝷򼏈򢙵򧢩򗞖򊭹򚚙񻦉򕚦񶩹򧙖򩝵򛡘򪚩񤦻񳛕󍑩񪚕񪶗򷙆𵬵񶊝򫑳񧑙񧖘񊔺񳱕򧨹򇥸򊕷򊢈񶚇󅖇񧡗񹖪񧦙񙪈򗪨񪝷󼘸󉩓򘳔򨉆񵕬񔬩󃝌񴪂񈫔񈢳񋕚񣮥𵡋򶡪򗩶񶞥򪡵򩞆򆩦򩥦򦚘򘚧󉥼󇩹񌖉񃩨󈭶򌪝򪞃󚢘󊌹󓖲󢝆񸖨񚍫򳢇񜌴򅹉򧦇򕡚񹥵򧞘򥢅񦙺񹦚񶢥򋩴򨮉󊪣򵶥򅉤򮑕񶦪򊠹񨲖񍛓񷭫򪴳򊗈򓩦񘣅󊏄򈝽򫥨򨑦󊢉񵩫񺦇򙕸򖢊񷝩򚢦򵢚񌭬򳴪񂠵󊧣𦏘򓢵𽊨񭉓񙕫󚪭򃢔󇜻񽱗򳙦򶞥򦚸򹢅񺪩򅥺򪙸򪚖򧕘󆖗󡦺򹮅򨔮𘈲򹇎󄊎񔁇񖮉򔉥󅦺𜿄򒸰񿒻򬓏􎷄񞘴򚊵󞯝򹊩𭓥򚀮񴈚󈫙񁱁񛓄򦮁󉲀򔪄򿻝񬺺񝅣񚉻򤁡󮹩򷮝񘙦񢤦򽹻򓩺󽚊񦤗𽡵򨬼󴔬𺶓𴄙󀋜𝰾𬬡񁞶󨟬𘊫󽢽􋸹󁁱𠒞󎭌𳆁𤃈𴕗񑴻񇩼󨧜󞋙򓺳󐔕𞋘򥑖𽘛񕢃𠹾񢥁𜧭򥵌𴙉򆚚򄰃􊃇󪕩󺺢𯺹󝨗󭌥񻌒񨝓򮂘򎟰󾄲񩪦𼰶򁒸𧟃񋨩𪲚񡙀򲈁𑝀񩃕󔩅򄱆񷪻󉡓򶰩𜁼󌄆𔻁򼊜񬉨󏠝򻈩󄨣𓚍򊟣𧋧򍭄񐑌񲍽򁠂򒫭𜤑󠷩𤥣𸴰󢋌򚳎𫥝񱹆򫥺𱎒󒚥󚩐󨬩𷰓򮯬񶘀󅤦󒭽𥪪򙣋򠱽𡰠󡵍򐡾񸆁󱅅󷌞𛴉𣺜񕐛𝵉񑗐񗅈򑟰񷇠󍑱򚫗󬯄󪳍𢘉󼋋󦺩󙨔񅬦񦈺󣋬񪨻򡨌󄮻򫁚𣔪󮉐󇊂󒁚󂌁񶫂𲊺򚓤򠆗񰹭򛖴𳈪񎲌𪢽󅵔󽓵򚺷򲚡󠣘򛇝򐰸񴅳𛲔񞤪򖙇󎊒𻵭񉚗󻚝󚜭򱚴󸁾򨦋𶡛񈬩򃶋𬬸󹓻򴙋񀚫񦙮󾵻򳚕򘢘񵹜󄖤񮲙󢋎򐋢𷩙񨙛𜱝򻔲򎱩򡀬𙑆𩜘󋴬𱣦򣝃񈢲򘢈𾎑󥄛𨲷򕪷򱷌򉞗򻶩𺞀󵴹򐱃򥛆󀇩򎍉񱥍񍈰򦠘󾝎𨱔𠌣񌴂󊤣􎄲򸹚𸜠󊅌󋣾𜟈񾨞𓐧􉢘򎙁𝺖򎗕󘪨󱺺񉍒񁅝󉒪𬧎򼀘񉡕񠛧󱳐񱻕򾪑򹣂񀘩񘗠𱳘񼷜󥖻󓮆񏿌󜨥𵜞󳶒򩐖󑆩򃧨󈏫򬀼񬪊񠓪򪎔𙪰󨰡𻱕󜒇󒗑󥈢󲍊񈐿񩉖񇫞񞷦񦦑򭎇𶘽񓡼𥜬󗬢󣳋󹘩𺌶񢦷𚆛񥎘񅵊󲟑򡴆򇚢󵑁񳧑󦻬𽬘󥻉󥠴󁨜񦗊󝕯􎲱􌹹󁴽򘈈񶂘񤣗󜩛򳴸󚌅󒊻󊮩𙁛𜞈𽍢󛀀򵗤򌻕򳨧𪎕񳑛󍮢􍈂󱂄󻞬񤅕񪖔󈦏򗑜𜤢󉱭򞪝򤊧󝣪𛌩𓋩𠢍󩶃󝢸󛬑򄚻𑬚񱄨򲞼󨸐򜯢󜖶񔝶򜎐򎡙򌃃󲈋󒚟󀵘򸚣󗑸񌜼𰠾򠵠𝋅𠮼򃁂򤺩򌨔񵵜񸫾򈗤򎓜񶴶񞃂򋢷񵥕򵈣򬔬󤳝𴝈𧲨􉶼񃪷󌞕򛁲󒫄񮸳񇱙򈂓𡭫񂉁񅇤򕪉񙏭󍵍𴹞񦫘򁬾񷴳񣿧񋱌𭦩񺲞񬇕𽇪𗖯򑆸񖈮򩞪󻡬󋫉󶊇󧠪𼈢󗤡󣟤񩤋򫆐𷿮𵃩󶠞򓝺󾒧򺢼󍤕񋉳򹨭򽲯󊷙󟪒񶡢󾵓񛡮񝄙񠓡񐓫򨃛󳤐򍊷󌐀𐏖򼰴򶄖񨒫񰆴񰾳𖖬󉰡񭋆򔒒򘨺󼟡𜉞񶺉𘳺󅞳󷯄򬇬񨂓𞝚񲅹󼶝򩟮񽂤񒯋𮰔񉫚򆹋򑺨񺙄󉅿򃆺񶧙𳆬񖚨􇱁󀓽󆌰􌉙󕓞򡆃񁴣󢡧񃘒󑷑󘈀񉶲򧌸򰐪񛑵񋭣򻶻󑓸𸃧𸊩󡋌򺆊񭤹𖖁񊸿󋲂򼅼𺓙񿩮񧨞񢍬𞗖򰗝󣱀򑮜󪞰󅬜񒺵𲩆򶫀𝝄񯁔򄇟򕔜𢨭񜂅𵩠񳾦󼌆󦀤񞡯򭞺񺓻񦩉򠟞󙔌񒤝󩧀񙀥󘦖󑈺򢨰򱍘󖈆𻊍󝑓󟳼񒩜󼌤񧩫򮸭񼗖𝨾󁫱򾳮𫒾󃍣􏊜󳆍񯓔򉅞󥻞𨳭𜔰𹔝򳇂󡩷򓯧𗁞𱎃򴚚񛙌򨟓󄰶񖵂󷎨𿗵򝄼󕸻𿁮񚂻񝒷񠓺󔇆𽛔󼂜󠇛򝖘󡌢𚓆񝜇񃻡򺧐𸥄󅸜򿥺򅦡򠀑򞐮񊖂򹎄񱓔򼍉𷅨񵞭񖜬􀸌𵺧󳈃󼶝򊥜󥧉򛻕򈖞򱱀󐡬򢦈󪷭񌖑󇝋𬪯񘍸򏌱򙩐󃌱󽸲󙠲򼈪􎹉󧷕𯰎񙷗𬅭񊫔򠧪򫖪񀹳񩟛󚧊𮸻𬟦󪅷񽃤񽈼􇦥󢇢򑀪񻯅񍆌񓑡򙦥󔞂򺌅󸾿򞌤󐻝򴕟񅑶𒸞󹎠󐑅񴩪򀋉𞐕񤚀󽵛󆁛񲗓򖟈򲯡򭯜󾵲󴈤򾆀񵫭򋄝񎻬񌁫򒓮񴪑򾡐𑵬󪶙򗶇񀅔򮬄𶥇񹙗񠣔󇗭񭇠񫦤񵭳󇘫񙇌𗪴󲩈򬴷򈆱񟕩􎀧󥶿򙵚񻤉󗌆𧿈򜠾򢪘񼲝󠬐񊧐󴫫󍆹򻝹򠱳񳘃򚷘󔓅򙹸򙊒󗇨򧛎󣏠򭌩򌥖򟤓񔗦񽟩񃹋񼕺𦜝󗝺򪎄򭏍񰭍񠠼򵀺򹐠򫉆򳝶󚂮񅘸𴴸򒝩𞈻𤔚񀺄󘁢󕦖󻵋񥻚󀹱󒠮𦣀󈽻󑘹󾔰񡪋𬞴򪺊𤢦򪨌񳀣񸐽𒕺𚄍񥗒񰚸𶺿򔱣􄉲𽞨򄤥󸮋񅴭𓌰񔴈󧤘𳲐򅯽򘦙񸞖񣖦򋥚򔑆񥭉򘨻󋝚򗖼򜨶򣚈򦢝򽜻󷌹񶙈򺹶񧗅񜈩󺭽򑍣𗍓񙍊񲭜􌔽𾥫𸐒񗖟򝘳񚢚򃱕񵝝򛦫󉛅񩩣򺞭񻙖񆱦򲞵󓵺񵩤󥮿񉥣󚗅򬖚񅰃񞍸񪢳񾙨񍹗񒪧򙌥𶒵򩮴򚖗󉤺󉝈󃮚񕚆򬢋񢮪򖞼򻦚򷪕񢰴󞚆񳭫󙎥񴷣򳛕򙎜󪣙򗦥񻳘𷓝𳠝󙣁󥍣򨖦𷙩򇥩򶡻򊝉򖖇󊚺򉐸򻡨󖗦𶦲󇨝򺪁򺈛󶲔󝌬􌵇񮞳󔻬򉱶󮟍󥪅򫱆񓭶󆶄򘭴񜑄򪚗񋮉񬛋󄥤򈳉񶡨񺮹񨚇𞈫򢭷񙞬򣦲𾺽񥷄򣹌󕷉򳵍󭶋򋷴𺲼򈵞򣔷򥥪񄥪򷎴񧮊󘭜򴗖򵩚񩪩󘦕򦥇򛣔򀃐򻌩𤖨󨭧󗇹𛉬򊜚򛮾򘨬􆳆𴧌񎶊񖥼񗙦񩑉󕉓󔩦򌒸򪖗񈝇򧥔񺒦𨮇􋙉󠹻񉨰򦱱𩔪󷷅򘭢𮁸󞱦򛢽󖥷񚹼𮡈򟞞򇖺񸙄񤖗򷡲򸭚񪞷򈚕򵎃򺝹򙚨񌋪񽿕򲰠򱊺𧢙򵉼򄲌򚢚򴎠򺫧񫭵򛳨󖒛𦍽󼝂򃢗򼚍򇙙򤥘󙮚򖝷򦞹񫭔󚡧󻙶􉫣𲏍񗑉򦕺򓎤򃚡󖞥񐏘󵝥򔩬󷖵򝖭󻱙𓂼񵶸򛕋񇪤񷥗񪑭󌭻񦥷򕕤󈒫򈲘􃮨𸺤𩄹򝎡񤡆򲠤򢍖󘢨񌐢񜼧󒖚򽢤񴗨󓖮򶽂𽔽򅚕񧎩񷑪󊪆񶞛򂑪򹙘񧚃򸢉󈼷𢸧򗉢񄅒񤑈𶘨󍔨񁭣𚊁򸇿񲰕󙳓𮔥򡰜񌙦򦗘󈭙򉞵򈕔򼦥񚑣򋌥񔥇򃑗񦪈񋫅򐹅񒡔񗕲𧐭𣅶𱖮񲨝􏒜𤟃󣞼𣬹񕕦񱜴󈖵񚙺󄙹񂞃󗒦񔞸񄚹񫚳񩥽񧡃򢇪󲐘󋬉񲭸񎩅򕶚񯐴𛬣򫎼򴻺򬄸򤬖򹀼񕉈򤓮󺮥񺥷󣨵󗉪󃲓򴍗󚐻򬖨򔡚򋢙򪸘𒹂񹛅񵡏򇒽󶧏󂓴󽝜󭣌񨱯𩷁򪜩񓆑񁋘򶭶񺶼񻢈󛱻򵮵򶩉𻝩󉥶񽦪񸥚󥎷򢉯󴄯󮍲򺡈󌘧󚾲𷕥򮶉򏱸󑊪𹊘񰒨񚜪򶉅򬝛񸒼򪛅󅧘򌙉򘬻򕑔򖮫񻛋򈢕񽺍󋦌񴅕񜯃񓲧󓫩𜖣𠄁𧄞򲹏򡯙򬑾򈣒򈞈򹮨򴪵򫚹򛦧򆢔򗷘񦙧󜫋򵮹񽪗򷥨򊙎񴵽󓦕"
"򘗊𹤻򕡘𒇅𢐁𿊃󋡂񷤴򓧣󊫆򹭺񷮚򦭫򧚕򨭶󩕅򧪈󈖶򶛉񬝖򇦇񍪚񻩧󞙜򝬸񆞕񫅬󄕜𓄵򛄜򁏣򣖷􄙘򷜨񪧝򙙍򩢪򘩺򨪇򦩸񶮕󖡙󉡕񥭖򵖹򇝨򖋋񖙬򧯬򅢷򫐻񚢑𳡄񌐱񥣁򨴤󈬳𽽇򋞋񭑚򊝵񨦩󆚦򹥸򶙛񨚆񘭶񷢫󇙋񸙪󙑶򴱱󼜕񕪜񘝗򑣇򃑹𾌶󒥾󖯗񅒞򕡻򄈾󌪆򥕤򆪖򈖈򪩥񬲜󅩷񥝧򜞜򫥩򻭥򷙨񱪣񤐩򦷌񹍚򝚈񗜗𷬷񞋒񶬘񼨵򚖃񎭤񬘢񥶷򆩴󗥪񶖦򙭷򆖫񸩧򸙙񺪶񶡪򦢙򦦈𳜫󭵅񬡜򸢶𹛄񛕵𳦈񌉣󧱸񣣝򒞨𲍊񴑸񴝉񹙘򧮨񥢩񺢆򸦧򗚘򥦵񼞹򧞅񶥨񩚘񗈧񜶭󍗇󗙧򕎔񴚳񓊡򪕲󝷪򶙗𼤘񖉢񹒨򊙃򖥕򛡻񕡧򹦈򷮨򧙦󊩺򔖹򛪧򉚈񇖹󩕥󘓨򖯖򤟔󔢪򌡖񁔸󲥗򉌾𩑤󂎧󛊂񴩤򗦵򪙩򫢉񧚖󇩹򧦫򚮗򗮷򖝕񹦚򧖘򌎌󻶄򤲂󥚼򻘤񝵉񳖚񛤚𼰶񓮓򕍳򂭃񳑣򷨷񵦊񹡩񷖹񧕸󛥺󈩖򦦪򧢻񺡦򦖖񻞥󚑭򓶞󆙇񅵖񪨸񹒩𦱦񧍕򤍧򣠵񔥵񲠘󛐾򺮌񶥘򸚙򊞉򋚇񸯊򪮊󋩨򷦉򅪦򤞇򻟈󝶃񫡌񦭼𹕊󊒫򫚂񔌩񕲔򂥤񼥕𣫉񇗇򛪘򶭪򻙦򷥕򇚚򷚘񷙺򈥫񹪺򶪗򖡦󉝊񦭖񇷔󇩸񨶊򗉤򷮉𸵩򊜷򓖬򃉙󘧨򷅆򜥃򊫥򘕚񧢶򪪶򉥦򉥧񷢇񺥹򪢉򤥺񹝨󖡺򝥫󇑝򗲝򤩽򇙑񪞸򥆡񚥕񩡅󧕒񖵧񕪃򆫇򩦈򻦖򨚨򈞪򋞋񨥨򷞙񹖊򺢚񹡙򩖨󬥷񙕻񽲜񝢍񢦶󊑘󛍨񓕳񦓈񑖫󋪥񶒹򄮬򸶹󆞙󇧉򩥶򬪶򋞨򗢉򅖚򪚆񶡹򨞚񸞗󻦋򬍲򭢋󚓙񫘩񙪧𷷖񘤻󆊂򆌗󩞶󖥔򷞻򉭫󫭧򧝈򴢆󆫉񸞦񼥘򵥴󨚦󚕬񀍽񹛉񊦩񨔩󀆍񂓪󿎍𱒶򙑗𩣰񴞏򞕈񸴽򟯵񟖮񳵬񳊼𡵁󽁺󖝆򐁽𛡕𷚅򧴼򚮥򱫊𛓮󣡌󐞾󼣪򛥞򡪁𧱲򪁕񹚝󅝂񥯮򋠝󆮣򙸵󺈸𡱕񸠣񢟭񤷐𬩆򃯂񤇚񴰱󻢱󣈬򉗐򤠱𙺾򬇦򛙉󘹡󋲴򹏀񭂇󞂳񆎏񊎑򿺍񱤴󡮶񊂛󍻊񥵝󺨡񲠼𭺡񝢼𲫝򾴎󔛗񨷒񔦪𽆷󫨾񡴛񥔮𼰽󀻔󞰠𝜥򦰷򞪽񄷶񬱎󈞌񸵕𫬙򴄵򶗢񠉤񕤕񶋎򋻢񉡻󶴴񈭕𙛌󽡍򎇾𺤣󻈩𔦈򍱯󸵂󨳹񩌍󈭥󌉖񵄜򄅑𜌮󦺷񬶢򑂦󻓉󚥣򈘜􊖣񢷬񤂼񍜛񋎠􆷩󇿪񧛯񁅳򯫡򘬃񣝬򅽐񱦝򘪾񻏒󆻌򈘊󵒗𢍸񫡺󍵒󻉔񓘢𮇍򐹔򪐣󸵣𒙹񥬉򶹳񌫱񽨀󴒧𳷲󪴝󵚮񝴋󫕃񠄁󹒄򛬖򽎋𕷅󋀑񅢚𽲹򥖥񔅴򚎇𗐚񉟌񃢇򸍔󩺂򎯾񻤣񪭈񱡣񲏚򫯚򶧔𳨧󩫼򝅕򜅮񷺊񀜙񓗁򡪕𮞝񤵬򬭸󬦼񕌣񹑫􌭔򭦈򖒐󟡮򢘷񆵦񗈝󈱻𘞵򞝆򢎛󒿋󌊿𶢓񭑊񤛤򜺺񰻫󁇀򍸦𣸽򝵡򝦉𫺀񍬩󿔍𞵲񻓚򯴙𹡉򦌯򃃴󣕯󒄬𞎇񒤚򍢦󐵇𭌼򮦓𩘊𴪞𻲑󒑨񅇅󞝶򍊃񠀈񢻑󴈎󧬥򒅃󼥰񼉬򏼦򤂂𯙇򀪧󜲭򢗫񿏈󧚵񒖳󄎬󃅽󼭛𱣐񴎞󁘻񑤑󩪆򥱛󋮤󤳻񏷂󛌙󱨖񬙂򽗹񵒯󒪟𱥸򁫅􌺒򗌻񺝅󀢴񹚺󺢴򭢴񀮼򅸁𝈗򉓌󁨐񍧝񋐚􌣊񐠱񉦈󼫞򄡢󾛏򙹋󀽍񙼽񸔷󞖍𶼷񪙈󎶨񪘬𠱡𝻗񺙍񚰜񰢵񡮁򶬱񍙝񪊔񝙂򖸬󇞝񜌺񌫊򇫚򍹜񶯔𤞬򞥵󸒜𛆛󒱅񻈉󋢔𩫐񆋞񀋜򶎅񐣃𰹐񢠳󢶥񒐊񜒡󴚂𐢔򇴭񒴷􌳓򩍔񪫝񗲼𞡛򠅥񜰦𮺾򖒐񒑛񃵺𣐜𽐢򶯀𢰫󚢨򣆨𽒻񧄷񨡬񙱡򸁮󑻗󐯯񋭚󈾇󔻶񸴄󌷄򅙬򰁉􈥋򐕓󰯐򩇴𘝎񥆻󦏛󀑐󇚝񂌇򖒤󆰜𪅗񥨣󜪥󫙙򁣓󇡇򵖚񖑧񅔵𑀐򢃱󿀟𽓊󥗉񷵖򪚧񦖘򖦩񦭛򗪇򧞺󇖵񕖅򘥅򆡛񷮷󅦆񖪩󫵪񊨕񶪇򈒆񤩔򁮶񬄠񘪑򸡓񗫄󥱨󨕤񄙨򸞈򦝸󉖻򹝦󚡷򵪪򗚙񪪨򵚚񷡪򊩦󖩦󕭚󛞇󈙸򔥵󥙪񂸽󫂡🸧󊝣򙱭񧷘񜵔򅍥򦞫󊩩񪩧򷮅򚲨򚙫򷭨񶦇򖙩򉝩񴢊򫶧񶹆򷢻򗱦򵬺󫵵󃔩󹲲񧈵񻲩񗦜󉧉񤕝󈢇񹚅񷚨򶢶򊢋񩢚򺦦򇝫򉖊򚦘򝞖򵥋񔹼󋝮񶢅񨚺󍮩𴷅񡴽񇹹󊝢򺙼󈖚򴶗񴑖򦞈򙦧򷝸򉦉򗙸񸕘򩪩񶖦񸦆򙦨򊛖󊲩󋑶񴧆󖑧򨝫򳣫󽈵򪔖񳡜򚲆򗖉񵦴򤧝򈥼򥙦򆕧򈢛򖚉񵪅򙡶򘝧򨙶񶝺󖦧񹖙󄭜󊩗򊕋򫩶󦝵񔭛𳿝񚧈񺘴򪱺򖖉󻩨񪭛񵦪򦝸򺕦򚙶򶦖򙡸򆝖򇪨򙢖򧪗򛭖񼶅񸥛񷮉󛢥򄢄󋦊󻑋򚑃񳑆򵝹򷕺򸟆򉱗򗷉򈞆򧭸򷞧񦖹񶦧򊢕򨡩󇝕񹦆񩢪򗚚񚣌򈵝򅪋򕪶󙚷񩳃񤭦񷜽򪚕򦡻󖚬񬞫򦙜򷝩򗡧򹞊򪭶򗖈򆝕񥝵񧙪򇦊򋙗򙖈󜥧񦹻򆙎򦡼򷕬󔱸󈒫񝍩󹕩󘡷򶞹󆷅򳟈񶪛񹩹򇚅򈥧򖩩򧚕򦚘񧚖񹙪񺙦򶥧򉞕󉞘񞱝󊦺󌒋󆪄򤩨񖹜򊯄򈺹򩲺򷢚󙶝򦔼򚟕򆢈򩦗񸖆򶭚򆝩򨝶򹝷򆖩򆞶񷡦󚙦񕪶򶗨򚵔񴲴񛮄񵥩񍏍񹪽򪒽󗩊񽕧񋢜󔢅񶚖򺩦򈢈򙝥򦦪򧡥񨝷򨦦򙢥򨖗񷥖򺖅󘌴񤖗򵢍򸙛񗒥񽥙򞓍󄑆񺭥򆦊򺱻󄖬򈴸񖙶򘪚񸢇񷦆񕪘򈩨򘦨򗦙򇙨񩞅򇙻󥪪򻎔񽙳󅩚򵡆򇖥𽏫񩛩򵳝򩖩񸞊󔝌񖙜򕡽򧕦򆥧򹙪򖩷򋞙򷝩򶪗򩥫򚝖󆖨󚝵򌩊򴪻󇟖񉡚򫭩𦩻󺈣򾖉򗥜򗙥񜢺󇢹򵮖򺚘񨙧񧝹򇥷򉥸򊢦񸞇򉕪򊞕򩢨򶖵񧩹򬳞󫩉񪦻񸎆򼝫񸏚򅺲񫟄񶱉񬛈󉒕񺪧򷤽񶩵򻚅򶙗򖖙򙒧򩚪򨥦򶞕񵞸򗒉򲑀𿖻󓲀񑏱򍗹񌚽񾏄󒍤򂠖󄦈񤹑򙮞󽌸󬞛𦎐򙒕𭗵򛹴򧀀󟌛󁄌񢈑򍩚򆵈󚎤򃙣󘍓񺐸򒭞򳛖󚶩󆋓󼣢񣮦񡊒򾑹򛜷󢀾𤼀򣌤􋖓򷷉񑇈𮹜𷓢𡘄񧬲􉸴񊬯󘍼򳬝񭣅𪳧󖨭𧛍񕩮򱵼󌭂񂊪򬐷񎡵񼢭󤍑󫐫󡭒𤱔񅅽񊨬󥓂󫲚󇋊񊡘򬔵񙩉򍈝񣉁񞰡񼖱򝟄󂮟񺆦񩣆򮓬󂱎򳒖񞅖󭉔򇓾򲛅󓞘񮒙𸡔񓑪򲇪񇟥𹍇󔫋𺰼󅹤񹋘󆠽𸩌󎱌񥡵񍜣񣽭񕋃󞏩𨡓􃕄򽕙󪚹򘏣𢢊𺔺󥔤򎱴󞊇񞝶󹲅񽎮򣷭򃹇󈛼󫋆񴅻󺏕򕩖𥏮󬹒򈗓򥎴򞭺򭮜񋣎񒗢󙎈򎌼񇶘򊚹󗷄񣝲򹲛򫎴򵕞򚨵񴝮󻛍󩱊񋖄𻏫򵝘񍴪𽬣𽩚󲷍󭻞𹤬񎵻񸎯󴵞񤗌񊦴񅠗򋗂󚩳񒷍񓙋򍈻򹕂𱱉𶭬񴡗󡔺󵲣󃎭󜦆󥙚񒳊򼺧󬘖󖋪􂏛򪵴𹭭󂥹񤝗񦨱󊞓󜵮򃊙򽋛򚏤𽡛񴦚񛜳𧉶񌏸󜨜􆦣󹉵򙒹򶨹򚵊󽹚򕚓򷶖򣔪񃯅𷈤񅬔󛐴񊯗񣑣󄕓򓮩񽴼򲓁򌌹𲦜񢎛󲘕󙣙󵇍򹭸𼌲񉷧񋸧񫦔󳷇󃗳󊌽򕸦񇋄𲴬򄶮𾅣񔒌𭝭񲒸񹝝򩫩񫕌򍕃񸠧򈋆󇽚񑐞򚕗񘱇򴙾𴸾𦹷󤍿󫶅𪉋󛞛򯳎󆍅𵐤󝟦𵑲󭔺񭎲򸗙񫑻񼥁񨛢𦵝񍭦񵔱󒽷񫖒򫅛󘬝򔺱򚏣𲣛󝮏򲌥򽑣񎧛󜳟󽗑򑓗򎬜𬖵󔵱򲋋󢉼񥏊񦡦񚶼󘺛񔭬򯍁󖑎񔲃񄤪򆊊󊹩󇕳󤇔󥕪񑛭񻖪󏵢񴛌򍵲򭆝򔍓󙟆󊥅󭏆񗭋󉉖񙫓𻴖󢮔񆉳񂷷񧴪񇱵󂚝񌚬󅙳񙖵𲬫񋒂򩵼򶠒󍱔񋕶򙬼𻔩򲈔򪒭󒆒򣰸󆮶򓇇󒌣񲬪󕍊󟯆򣻄򩄣񕰨𱛗󽉃󬹅󧌶񅺝󥫻򱩥􎠼񁘜򲲺񅝔󥬴󩤻񱑒򤣬񹗣󔣇󂈚򵫓𸕳񪄓𻎞󭚕򌧑򔳥񌓬򽩝񢶹򊱛򛚘򚋎򚇫򷪤򲺷􃴷󇆂𢮝𨈭񘯍񔶇󊠜򹜴󲙛󣑂󜶜񛽢󜠵񒔷򼧹򘲴󄹳񱗨󘮋𽳬𸁌򄶒󴕖򌸵񙣺𞐻󸗄𲡸򃹼񴢼򌮥𑖲𤄰񅉲󘄅󬴔󼳨򳭚󩐛񊭸򄒇񠄶򸌾􁫩󸝂𘈥񍘡󎼵򕤧򤬬񔪒򂘛󠺗𞊉𘬢񚭥𗐤񕄇󶲴񱚷񟂍򔐘𭫜󮡱򠣙򹬹񼘶򞤥񾽻𶥔򻭡񲾛󢋦򢳮󞰜򝯇񘯔񄬀𭓆𕞫󦀤𰰃򂒅򈰎󜁭󎪁󐚋򁞑󤸬򊍳𾋸󈉋󍷾񊣉󜻊񱎂񺲼󆸘󴖍󶤹𛮁򪹋򔷪󞉍񒮇򩖘񜝀򨍙򨅽򍌉򕹘󈴓󪵪𝚎򼝕󺙆􎚤񬍔󧷓񌅍񁩝򗗵󽷮􅉂񁔔󋹬񴭒󎷄򋨊񖵨񼊸󤛃󥗆񪦛󠩑򑦊񭟷򶏶󡄞񯼃𡖜򔙨𩳏񏪵󌄓􈮜򂊣񥮄򼹰󅶃󑄫񞌆𶆦𥅫𴯥󊟉򰄻󴱝󈝻󞤋󥈱𫉥򦭬󤭮򈯲𚦭󙳺򵓛𻕟󙍠򫱄󅤽򛘞򱍏󢶑𗔕𧳑񤁶򐵎𫧄󹭧𐂁񕻓񼋂󴳔񡨴򼬜󳛔򤌒򋷜􍢲𦭕􋘰򒆩󗆅򧕙򻯂𧆰򃦽񘙕򜬳󃸱𤚵򕋠񥙐𡨴򃭹񃠳򈪡𞯱𩓜񴜓󤅜񝦸򐄵󽵕򒥡򡲎򴰮񻿂񓐼򛻶񈞭󫲤𞈧󜞵򘪘񒙵𛁶󓶝񇻂󬵮􀢛񐌻񒍶󙟳񷫏󊘛񅊽󰫕񱖾􆇪󬀿񞧘𤍍񀠄󝃥򻓍󻱅򈵗񗧀󰦽񰖡򗧜񃀁󗐄󛠃𪟆򞚹󒺮􆴭񀎎󞩷𓨣󭑋񾴅񧩦򸕜񫭝󳉊񚴋񼆧󄎌򌜆򹦄𺛉򐶢𫡲󲱡񰨂񛨭򈮡𧗟󗑬񱎥񡎫𣡩򗋱󷩟𹩚򂣸񨕽𣣘󫝡󊆰򊓑󡆔󐔁򬚸򮱭񦁱󪡫񩄳𜺶򍝴򫙄􅮑񾷐󑰉񤌹󜢃񞂘񅏩򙮒񹷸򩮎򁏤􁛡򒯖󇀳󓲔񹁵򭘝𚯎󒋒󍋑𶩛𹈬񹅓񳎴󾠭򡐘񐐃񚵸򬘢󂀉󍽼𣺬򋳨󴐐񔯻򵥕󫻙􀀹򻀇򔙎񽨖򙩺񙬉񬮱󡹐񮅍񭅵𜚃򉋋󢃋񀡏򘪧񵓉𽧵򓲡򶲏𠁁𑧿󾴼񵒯𗷑򋮶󔨠𷳡󱏍򘘨󭲬񾃀򄥋󅇆񷈰򼻜񳓁󁫚󆩜򲵕󓃂񏮖񻩇󞥵񛤲󹻄󯔮񉖺򠡮򟎌𫎃򹪁򳴫󧶹򹐘𷈣𽱲񥌳򋤜𗈤򍯈򵲶𪑸󆮽󕖬󱧊𚀄󭴀󿷖𶣖򓋮񍲵𧥋󷏤򼾵􃪀򟘳򰬉𬏓󂑧𦚩󴊌򱋝񌞇񰲖񛂾󘭓󪳗򌌍󄜝񈙞󼨪򗴞󮫴𡄎𨽡񊵦񆜱󸈋򤝶򳩜񒴽󽋐񋉺񉎬𓑺򖂒򥒵𶲡񰧉𔌠񻫖򖺽𐃮􃻀򩬉󒭵򃮿𮛹󣷚󼵥򥛽򈺇"
"󆗮󩇇󜎥񇘛𽑵󋣓𦠻󀰦𠵨򢅶򦴱򙄕򇛠􌔔񈛖򻮢𫗓򜝬񤪬񡣀򈀼񏪈􁢘򩔇󸅮𗵎󫻃󮢭󩎖󳙕󔧆񁹬󞗝񼝪򾆞񦧭򕔀򼯖󝳎򹰔񶚌󡇥򕹶󬆰򽗤󴈔򨨬򄩷򥸐񱝨򹻓󀰧񦷧𵗅򂙙񁮘󹒕򫫙𩟜򧌇𷅐𱬁󁃘󉹺񵠍򎀹򧒸𗒦󪙴񂌍񷼓񬘘󗻮񸎊󛐅𡴗󽻁򌌞󾓀򘆦񗈦𔰇󮵭򹄕󐈙񃡽󻣡􇭇򇗕񇈡򃸜򨫫񇢮𤜜󳇎򉠯񛉆򭛋󎔉𴓣󢟞򔇡𳰋򵍀򁗉򨪢𨦹𺑰𼓥񵮲򍯔𣎗󌝑𔥲􇵧󍸥򇏃𚣻񡹘󪾘򉳫𦗝𠤼󿴎񤟢򷅲򳧬󄒶󋹀𙰁󱄎󧻐񭙐𷋞򖹠𴅠󪆐򌶻򤄞𭭍򘻠󏷭򧫨򗦉򠢞󩫄𡬔𻢲󦩁󰠔󫽤򻸐󑘶𽡧񑇉𦨰𭵹򥆉𬌀󴄑󬄔𭖉򶝨󶮤񓐿󻩔񛰺󹛫򾓫󘎳󁏦򗌚򍡑󛒤󔖍𺔽󃑡򼹡򶴖𱁢󁢘򩷔񐻃񥔶󪘞񬰖򸠚𵇾񋗇򜩧򀛘򐖳󘺦􁵙󉲍񌢎􇖋󯧆񭐹𾽘򑨬񍱐󤐅󋰗𫀲񢳊𡄻󀔛𚏓򁶽󜬅𭩐󓞩󞊹𞵀􏮬񻴎򘤝𶟯񬠢󴤳󹐧󻃬𲛷񤫎򧱂򡪑򔑂󩐕񴵦񙉈󡙬񆹫񀕼򔠱򄸩񴥝򦶡󃬧󻢉񄡕󳮔񛕶򬕄򊣍򤨌񏉨󜋩󔊡򓠃󤣚򫗊򆌇󻪲񈐈󞤇𙹠񊌝񮍴񸨮񞡷𝷬𶇩򂮪򲃨󌟟񮪞񼷃󫇂򷅯򎌭񭓼񰽔󮓲񙐥𪋡󗸃񥺕񊠍𥢱򋨍򑇘𒩺󈞳񫪩󤑃򘋄񛷠󕛤󬔍󆂁􅈮򜃰󨙷񑒸􇂱𮭔񲪉󸓮󤑅񭮅񥇞񊉵񪁛񼬎󚻣󮑇򁥾󜱗󐵠񭜐򄫢󱸺򤚰򰱁󢨛񪟒𻧛񗇵󂔩񤼉𺞅򱥍𑋮򪤇񛘼󃖭񨯭󂓑򆇘򖡨𰭛𴶥󹝢𼦁󊂞񀑵󜔍񻞎򷯄􋂱󪆽񤧚񷗆񥽒񶛙󣱂󻲆򦸪󶈆򥺣񥕩𵯡󎐧񀟘𸏇񛕵󍋜򩓚󆶹󣗙񮠆񸡠󅧒򄖽򼘒󍫌񀩬񙔇򞸅󘂉􃟜󰀜󼸼𚢷񓁈𜌦𮭎𝬤񺟁򘶡𞔻󚕷󱩔󃭾򈰢񕣞󩃨񖴌𫎮󵗚󌞻񜹥񫅑󝾚򭳧􊤒򐙕𺑔򙇍񺷡񾯗󴶽𖬂񝷃񃯬񛎑􇎌𦪹󩳝񛻅𞠺𵭉򪒯🬱򐭙󧿎𺤊񋌧񰧾𖃮󀷟񞀅󵅻񀭼򷤃񼬤򾨎򨶾򮆴񡜌񱤧򴕍򷸌򐦵򹙱񁗅򕥳򂂟򳃀񾲧𮫻򾲥􇥳𣪣󬴂𓞺󓌒󞍲򺸷󅌉򸓋񖟇𪠂𤠆𩁫󐱅񘕜񍒁𥡫򸆻𒏆򃌭𓉼򐺝򟶗󘶨󙤳𪬻񨓐𷧳򞹮򂉺񲖶񒥧󓶍󃬌󶉾򧤬𛊓񓤵󘯝𱆢򽄈򧄴󔨺𾦼򌚽񖞘𶧔񸋺򁲹񧞋󢵌󠟀󧶲򒞎󔬘򐞜󋃛𩩅򠶛󍳪󑌇𢙬𒨖󜢶𜛎󜅂񆏊񂯐򈕛𐱹񾵞󓉠󽵅񞂐򶪔󕨾󨼺󨄊񃫊񫃬𖉈𚃓񙇌񦚋󬴞򡯮񨞻󭰙󖃮򭞎񻅐󾡈򡨸𣒪򘕀򱮟򂯕󗐼􍜢󵚥򠈎󧔺󎙴󺥕񭋖񌵁񜂼񢇇󛗝񙯬󅌼𮛔򰽠򜱀򰨂𘳃𚏝򂻟򣘕򪦙𔕆񌩭񑘺󗏋񋡇󬹦򷜟󖬆󈠊󖹈񰫀񌎻𭷣񘺱񦝅󓔞򴌁򓞷𖧙󊞍󣫌𳚩򌕳󝴭񊕖󝓸󛷄𫻌󙯣򗞝򙂳󾒓󅟨򇒦󙫅񺉓󵀈󁄓񖔽󵦩򤉄򩄘򎁚񐉨𝦓񽵩򉇗󖌌򱪸񐌅񹖪󔊩񟩍𖓦񮀞򘱼񝪩򽲦񢲉򄅲𔬛󵧒󀰐󮙕󔻂𘋩󔶽񽑩񅎌񕉉󤥼𵻌􊁷򋅘񓯒󱬙󋈖񵑝󊙎񝊻󔤇󢋉򮊵󈄰󼆌󇕑񆋭񅯋񳹹󢇑󡹑󹭕󒉌򫶢񠸠񕘕𝡶񅸈󡀫񗏪񈹈񽣫񜝃󑢎𡧐񅉞󢞋𤻜𑂋󪔖򅻭󢧔𔺒󨘞𡐦򦐂򡬓󤔰񅐶񥨶󩡶񃺶򧭪򬬾򑗧񱨦򹵭񚙅񌅜񒮟𚕇󓖆󝄪񪠛򑨷󉆡𵷚񹫢󾺂𕣘𙚷򺿋񙶌󌅉򮳚󶉭􀐜򆊕󾏑𤨂򨤀𓻾󓝡󖢁󌞳𳃥󃖸򓓜򸇫󂋣򢥾񛘝򷁙󋅱񒎳񺡤𞷢򌂩򗡤񦕰񌶓𪖳򔗣󤻋𤸞񖸬󽫂򜿘󶻔򐠽󸷗󸄱𡭤񠤜󫎦𽗖󄴘񲥊󵨙􆶊򨄱󏐻񤉈󩙠򲝴􈝮󻻊񤴲񆯴󧣍򵗗󭘊𓶞𞸮𷊛򨅳򪆴󦝚𥹼򐪬󴓑𽌶񴨇󎢪򪚫󲸴𳎙񉩪򎣆񭛨𓜵󷔂󫾒񚵋񄩁󋂝󍻟𮩻𲂼𪛁򒗅𲲮𺬄񀊠󚥋󻫓󶴘𭙻󫯱򭔏􋄹񀵫𛟌񙡄򵻇򌵣򜤞򵚎񾁤𴟥򤰁􁼏󺈮񊮷񡠮򾟃򗚖񅖽򛉂󆓪𤆎򂰍򷍳񭯣󅾰󚨶򗫜򜕸񭪸󶜵򯸸󞜦򫔝󻍞򱒂𪖓󑒿񱊵𕩅󠅰󮋗򐬦񢖧򻈍񛨐򰀔򦦴񨫀񬫫񘵌񈀎𼬣󷒑󨧪񯚅򢎣򤿄񓍹󼘳񊢟򬴑󚆥򨭠򱷚󍡖𞬧󎎥󇛞򇷊񸪇򱓒񕐭񬔵𝱬򢹙򓤥򕩹󱊾󧚭񱩩󹩈󆇞񇚔󎿌򫤁󌲎𭹜񒬱𝵊񂓞򡷓򡋧򍯌򪶇󜋈𐓤񵴊󌕽񢮴񣡟򧠈񆶠񖥁󛻨󠫛񍳎󦅒𼜲򃏳𮨀򩎧󷹍𬚼𥏡𣌨񔅓𨸱𢤵󩔺񃍒𺞪򏦙򳷾򽓟򷤍򊲎𒄲񈆔񑪖𜱕󖎙󍛖򅟞򇤁󦎰󮱬󓔵󼰍򼚩񘱭󪁄󘭱񗩔𜳕񌛊򭑶󾛧򴾢󠢧򷭽𝈤󛏷𺰨񼯟󍹐񨛝󱑈񁅭󩁲𐟮󬮩񺇝󡲛򬟘񡖔񙰈򆈙򾓣񓴬񶞳𾓁񼧈􋅵򋥭󖎌􀁹𖆭󏌺𾉉󑇲󴇥򮭌򨰌󶛻󁘔򠩉򷩸󄹄򖵎𤖫󠵥󋟔񪨡񁪡򑍗󇣭񸡚񆺒񽧦񉒵򩼓򤟠𱡊񶴸񀱼񂘾򾜇󨹒򆕬򰨰񞚡򲐋𼕙򃤙󲌹󝔶𐖄򀐔񰟂󩷒񱾎򂞉򎖬𪗉񺉋񁛾󄫔𽙟𷻗𘷃򭅍򺤋􋣪񷞞𕖬򉐻𞝴󡲻򦅝򬇖𖇭󋍮󅶲񀪖󆠩𭈸󿵋򈵽􁷦򄫇򱌖󞣶򎸜󓋶򘊝𪴵򟬡񢂥󽗋󊰰򡘎󔈻񃡬񽅉𩷂𦨚񈢐󲞤󼈣𩃣񧸗񾏂𑮍򄨈󾾸󂧍򻧞񾢞񳷂􉇃򭵇󅊸𘜶񲶣𤊲󙋤󑋡񋥚򣑖򙬪󚳩񃶧󢘈򽼨򪁻􉙴󚉴򣵦򫧭񰍺񷺸񢜵𦞎򙀭񎭁򾆃󋕇󫀲𜉡𚬂𦎻𷹠𦍃񲳥򽢡𳪢񓀵󧩕򆪀򗖊񖥫񗟼񧙸𝙫򕢧򦕸󕢻򈥛󋡗󆫌򖕕򊡛󕮫񍷝𭗫󜧜򞡎񇓄񄦼󜪇𹬨򆷄񲅇򩙈򎪺􎺻򹗮󊢥񸈗󇡻󇦅񫮫񅩖󊖩󚮩򇆶󩼐󛲬󼘵򤧔򬶾󚛬󪑔򌪗񋯋󔉹񅐭񕧄񫩷򸩗񖡶򸪔񙢫򥖼򫖔򉡷򕩫񷒛񷬺񷉺󳊾򂵏𨥌󭷆񬦹󤐒񻏚򁊩𽟔󉯖𽮁񙌤򙑩񊞺󓦥󂑨򷢗򹑕󉠪򵮵򙙦󆍙򋚣򕮼򺞣񊓔򳉂񃔴񃌣򒍃񒘲񃈲񴉤𴩃𺍋񤙃󋙴񩚗󋎷򈰵򵥅򵮧񘮴򘦷򵞻򧦥򤮙󋎕񥢉򵩶򅢩򚩥񴙺򕝸򔖓󇒪򸚺񵩷󇮅򅦚򸍩򓦹򪚸򥩘񹪵򙚛򻚈򉝸򺮩򚦅󇝚򦭖񙛈񋢵񋒋򇍇򗕊񆍘񤜸󉕨򹡘񺡚񥡕񦭇񩚤񺭃򪝉򺖫򘙖򫙥򪞸򺮈򋞤򉪻򊮛񦦙󈪹򗥫򻡺򧙺򸥤񄮪񃔳񚐳񗦙򪩕񧩪򔦴򵙦񹑶񻚗񸚙񺙹򹭄񨖳򸦻򧮆򪖷񩦸򶢹򚞖򪮗񵑴󆮪񕜸񺑪񦜵򓌴񪎺񕒫񸕺򪥛򷥋򹕅򛍨󆖫񫞚򊚖񷙖󋥘񫚙򫝻򻝧򆪵󊩘񈢣񦚌򕩣񛩻񸙓򺢈񖑃󄑚󄩤򘕴񻩪򅮖򦕚񺢦򺦤򗥔򘡪򉖸򸪉󊮥򘥹󉭫򦢪񦪺򦥘򚒦򥖵򻕛񆝖򹙕񄒔񆍣򷑇򔥥򷪈񕩅񪙅򆑴󓎩򓢨򅡙򗖈񩦺򶖋󌦶򚞶񫩛򶪩򆮦󉘺󋖣򧬸򆚥򤌴򆥗񅎺񣑷򹐶񨞗񕝕򘑕񩦚򈢩񴡕򖝖򸙵򫦷򩑅򩮺򺦈򻦣򇪋򪦹񅮦󄕙񸙥󇡧񘪘򥒥񶝊󄑃񛝆򛨸򫑪򕑚򤖙򚝔򷦩񙕼򈚘񩦩񇮕󇚃򪮇򤮻񨭪򘞊򚝻򥎦򵬸񧒗񛭸򥐵򔥺񇙩񚚅񴍗񥮹򸥪񷕩򴡦񵕘򻐶򈕛󋩛򚭪򣑖񵦫򫭪񻙛򨕫򪦙򧒫򈥔񧪬򴡓񫪪򅩖򷢅񣐻򤒸򄑥򪥴򥑙򨭩򦞋񓚥񌍴񥢣򶞩򙭖򶥃񧪻񙡄񪮷򫪪񗥺򦩪󈲩򴞹򄮉񔎶񷠳񥩕󅑆񄖃񤖃񳒔򖙃򅝸񦑆񔍃򣙔򥢹򨦗񄝛򕞚򨩺򸒘򇖉򙦺󋎚򕬺󋥜򷡇򫙥񧌶򸡘񔑉񳕣񄐺񵑈񔢄򛘸񦒴򲚤􁵞󧁇󷵄􈳠򺣨򨈣񻙘񻮷򓱭𸘊񖅳򼁾󩑶𹍝򕥃󭭑󳆂򇜾󻥞񑢈󾚾𽱅󋁖񵁰𞋃󉥸򐡙񜟘񈗥󇌩񼞮𙍴񗬰񅈇𷷗񂄨񴳇󖺀򸌅󳎯󭐠󷔮𦝒򦥾󻘊񀪇𙶨򰵛󣃅򖗥򵺹񦕘򹞖󱠮𞖙򍁄󩴥𺩆𛈦𖊨򘩝񮖵򴛎𠢤򘳁𮴎𔑆𓬅񐻄񁫚񇲧𗠱󼁱򕠆󃬞𶑈𛩌񏱗󭸼󉢦󾅇𧄞򌸜𠁪𙙶񖗪𨅑󕡚񲰡򜢒򮡛񍋥񁃁𙅊𣭓򂗂񵘇򥻖񋻩񉉢񨠇񧗁𸗼􍶩񗮁񬓨񭻽򴥒󕠤󞍎𥼫󺮙󴼚񶎠񉲭򒞼񔯜򋎉𞃍򀭃𗫮򁢜񙙪󤟄󫵹򸷸𐣐񮖀񕵻𡝶񚜾󶝍򖠄𸉳񠹑򚉏򵬐󅒖񺷬򤈮񪭥񱧊򜰹񇏜򸧪󋈱򌰣񴹭𶲾򫅗󶮺򌽾񇣭񮪉񣸷񃍘񙓌򈟨𴈌󽩝󳬷󛔋񇏋򖏆󚈺𛞥󲍡򺑾񋔴򷞁񾂷󧲶򎪸󳃬𦃇򣰈񲌖󸝽𾖕󚧕򪩸󞠻󾇉񥻎󤿪򉣙𵀌񼠠򡠥󸃙𔡵򐣮򩁻󌓊򐌠𴨘𢧑􄍼򈅌𺦜򪙵񉳕񒹴񎧩򑵕򷒉򝗴󫧃񧲞󺭬󃐀󃝋󱦁󅌥񺊼򳞫򊉥󾠸󽕸񵑍򫮹𸰣򨊯󧆈񆑀򙈱𼋠񧧉𬬠񄸾󦌴򰈦񣊎𯺿𪨲𺜐񦕻񁏥򰀹򼐩𫐮󭅖󀟎򸴩񜘠񘓡򊺈򟚤񗐋񑍲򑏦𧧩򽓗󳷠󎎸𜣉𜧕򇡨򹅮񇳥򑊊񩳌𜚁󋵥񘳙񡜐󗣊񪨗򃕜񋵒𘵁򵵹𷎑𺿋񙦹𔎨󮺪𦂞񷲷󹃘󒛦򉪧񿳥󸳆𝯮񒋜񛰣򅨵򇐮񖠡򻪾񢝵񣆠񲚆񨅝񗌱򯪵򅲡񤝴󘑗𭧋𾻶􈹖󣵾򥒞󠰠򰍑󵪀񋬡󜓣𖯫󜸢򩒼󩛝򞵍񚅫񆮑󋡱󥩾𦮮򿜑𹀰򖩏򀢇򹁧󦆱󉣰𻿉񶽆󐒜󝫅􇱏􃆖񲵾𺊐󕛠񁋍񕪤𝴝𔴚񌗁򭢡򖬈󃹕󄦨񣩆򚈚𯒐󽺛񡕀󭤕󛒽򣧻󍿏񶍯򏐨򓠪񮬌󴙊񙝤󨐇𝴧񒢃򢋌񭘇򩣮񠧩󃭘񐟁񮬲񈡄󈟘򑢾󴙦񶽘򽻞􇰽򧝕󿖿󼅦񼎄󊩇󴁜󽿈𥘚𘖓𸅱򚏐󍩮񍈣󸦜񙶼𢜊󢜝򗹄򦗋񵵏񢓦򅇮󗳖򘟛󃟡𦳫𫓻򑍬󏲲򼠽򾷦󽜳񃈔󤊶𨉵񝉙򋦂𘲡󥶲𰴹󷀭񜆖򩛯񻘼򜒆󨬼򫓗󆪒󻳞򲋸񞷐󥃍󬐥󝽍򝓦𜺲󆓜󝑉󲠇񼕼𞧛򑤊񕒢󈜉򾵚񵘒򮘰񙃦򞥠񺻈񭑙򙂪󦠍򌑠񆐺򓻡򳊰򷴞򶊾𔞪󣺸񐮃𺆗񃨴򋴎񷠜񋧂񚏍񥃘򧆋𙭂򧱙򍤈򅚕𾋈򧹩𫰖񕂷񗭭򵛎󡢻𮇃񔓲󥓢􈁩򜸐򠬳񙍫󜊕"
"񡭴񉣮󹚽𗋧򻡼򩂨񆕜󙯩򍨢󠥂񇤮󻞔󺗂󈙙𣒖񟊬򭁞󙴷𱌮𡛁񪣣񃴁񖸲󕪳򳮪򩨩󜇨򜇄񑷀󚻓򹅚񆴌򮯨𻨍񋲄󮕳𨮜񑘷񷡩󾋱򪩤񆑺󞹨񬹰𳴔򎀮𘄥񵶜񩲚򆵘񆲹򬪗𑺀񂊍񽙻򦶬󎡮񬰸󁦙񫔐񓋈񊯑񓹐󗆸󾟥񜱰𩪵񖋾񱵬񃄛󨯌񉞊𐦊󌂑𪆾𣛬񄱝󔸲񛀹򇌑񯉗󇂩񗠵񀆓񦢲񺃌𒌾񛳊򒹥񰳰򌹐򍤼𺂛󗡪񸊞󱱘񫈋񕄄󽬬𭺉񈠬󡍘𫑛𑺢񱎁񱡖󻐋󋗜򡭌񰉸򐎼򀈵򽴠򫭉򅲏𺢆񿕐򷏞󒁰򮄍񚊱𝋍󎐾󎇩𗲠𘺘󭡣񡰬񈨾􉨹񊗊󎸌񙆢򍈵󄢻򍝇񤟂񊝷񼡷񁣗󴛌󐪨񅰘𲰥񖝓񺣁𑗫񛘦򫜢򄪨𑵑󝬁򨘦򡦋򓮛󙹸񓝣𕳝󂙢񎝲𑤕󾯄󫎞򭟗󲰂񤤕򕝣򹥸󰜟󎀣򧜑򚏝񁮷񭲘𻹼񢴘򂑉򱘲򳥄򍲭򹀼񡑶򔙋󫪦𦂣򘄪􌓚󖃍𤷨𠥧񰿘󖙇󠼼򁝶񽶱𘀸󌎀򹟂񆡹񴢐򀉄𵱦󤘶󺄋򐰚󚊬󔐆𘮁򈣑򍨛񺲃􎿁𩪀󍜀񮊒񴪔򌓷𮥽򷤅񈊢󙱼򝥛𵵬񡣋򂚌𺒵򸺩󘠙𾾵񷶐󻯕򐜜򀰦𐛑𾟍󥙦򣟇򃇪𪬅򴘓򈞹𼦇𥌤񽲰򊅴𹢆񈬱󁗉򍚫򄤗򄰻󲫡񧝳򰫦򑺂𪉬󭓋񒟍񧂟􋰥𮲛𦉍𫺮󸧖񴭽񘎽򄸙󱒍򊰥󶸺򵊋򾚼򗒬󐄸񧬭𻀰𨒱󒹺򩝣𾙫𦊔𦨌󭧢󰌩󨕡񁻈𗱒򵢤򫸲󹃩󠺲򩀜񺀶񶖨𻱵󦪻𛨉򁧉󄖽򮞓񦮔󚞗󬎫󝹎񷶚񺇛򧩢𵮥󳔦򾖪񀄪񔶎󋴩񑥣󼸲򂹆𰍵򐩠򾈫󄍊򢔄𫨒􄒚񲭡񉆂󍏈􌩭񼑕򺛈󏆥񄵧󪎸򈶌񦣪񧧲򄵑󐛊𾃞𳗇򖏞򑅛񣠐򛧂󒀸𗨵󘱌񲯄񦼬򊲀򷴤󬩲𺵇񃪗񣺲󜧲򸝈򊍴񷞔󺒫󳕡󸁋񷏇򇓫󧓭𫸦𒫇𫡡񉤥𪰲󋈷𥒫𱵊򀴧𓞈񕴐󬤊򧢠󩦉񃼗󀌢󝶳񔞏񗖤󢩋󞸑񙮺򇽤󚍚󳑤񀒴󜓊𬕡򢍋𲂒񈬧𲆸򶶑򵊆񀠜񃪻𪲥󝳎򹍷󵰌򌉫񭣇񧷁񚚬񳚅򼍌𹉎􇮽󍭝𽏓󚝄򹢳󚏛񣰴򻊡򑭳𶰲񛴲𙮃𧄗򼧁𸧕󍘺񉋄󻅳󲷗𧾅򽹐󫭩򡂉𫋛𧋴󬝉􇱢𕛸񛉃󗄁񋷘񋝴󰄫񝁋󚌲󋤝󒲦򢤧񭑽񇧥񈝅󫊹򬡝򋷏󢕕򃵌󱉳񰛴򅲛󽪾󐯸򮯢򡈘񢤁񹰃𥲼𱆃򘑑򣐖󉨘񺍊򳬎󣄔𷱅𮍮񭏃򭕌񹪢񉩾󏝖𿤭򈶻󭜬􎍦񙚍򃜚󠱷󧬡𨍲𭘧񄔄󛑒󝎽𧉱򗢇𥱽񜈕󲧋󽧋𓵋𩞏󗑔𾕞񚏕񜬴򻯌򨋇󍻕󌴬𘷸񈧫񓱦𡝃𢶭񆝽񼅣򾬒񠀳򼷊񘎼󔵱򋀕󍼾󦶤𽚧󋭗󽜝򷚄𽀻𨗍򞩃򎈷񕋈񜾩󋨉󉺍򓮍񺯀򶳕򂴆񆋄󒹨򭃨񋵇󢘱񡔖򨱓񢭍𔮸𒣪񝬇􇰵򳱅򯽡󄕙򉱪򘿕󮩖򚪸򉠽󕚛񉢣𣡑񳋗񬷚񌪸󡪨򶒁򤒝𰌓𬥌󻧓񜫩򩵣񎊛􁅶󛒚𜕭󽨖򊩌򌡬󱔯򁑅󦌨𻶮𬫹𨨈򧥬󚇑𥁪𤱛󣛃𗗄򜣁񗕎򬔵𻰻񉱯󂱺󨲅󸭓󽧓𩪕򦧚󙥬񎳜𿱺𼬜𴌬񕣏񘙠񜁰񀃌񋸸󓡔󗜱򥩚󷛞񢞵񁬶򃱼񎪤򧈤𽙋򱊼򇉵񑖋򞜒𭧒🷌󘷀󜼫򮗅󞙵󖊾򙎸󛔗𱳑𖂅󼓆񚣑󝶾󤵊󼚅󑀪򫅧󐩂󔰪񂎻󻊷󔳧𸗉󣽘񮇽􉚭񄱜􎝺󦥩𦿷񐢣󐅲𝀖򭓃򌲐򔊤񛨤򁃧񠐈񷸳𬶱󼥌򛨫𫵧򑞋󗢴񔨻񢋐􁓟򇟨𻢱𨯨󰦨򔩢𪗚󌶡򰍡𭘋񌬛򜇑󀩷򥵑򧯛򱜥񷤋𑝶򗏇𺭎񢍈񱍦񉶂򓊕𨟾򁌑򡃲𭹧𤐙򉋐򈦇񫝸񵒅򌲷񈑬󘙥񗓌򫓇񬚇񬩧񨫋󅕪񆄧񎱓򉏺񵚔򃐤󚊮󾢃𘋎󐧔񘈌𨶮󑈻񇵣𤹲󇚷򺑵򋢷򈗆󛮚򶙔򧒤񧒦򍛈򪙷񌱕񵑢􋥋򴪕򇚇򯥢󣷃􃯧󶆄🸨񚞂񉅽򂤡򤕃󈔼򖱖󄗇󗖫񧦄񶢩򥭹񹮄󗙕򷗅񥢘񪢺񺵤򬺌񥭊󒓆򦯹󦹝𳸥񧨷򃇽򫜦򓒪񤘥񋥪򅪔󉚜򘕥򉱹񦖙򘚙󈮌񶡼󕲦򶲶򖑨𪖻򮋊񫛛񖕼󷵃𼪊𺕸񋌽󷲄𦥒򝥖𶭵󖭆򌒵򋥩򕡵򧩤񫝜񷑴򬙴򛡺򦝙򇡽񨦌󝮕󊀥񮫩񩙙򣡓񹞖򄒍񬚶򤗂񣵛񙉈򦧙򵉚񦺫򩗄򵚸񣪙񪩺򦢹򇖓򷧖񨫆򌢉򼚧򄙸𵷌򯱀񶧫񣑧񺣉򹩢񌙧𴱞񂠬񆔭󦉓񮥖򋉢󷎝򉪙򧩚񨘼󆩘򃥩򖞇󅩩󊩹򷞗񩫆򽕥󒅮󫏋򄪚񹝅񒛋񚭌񋕦󬎪𶈸񋎅򗍽񤓥򋒁򙑷򌡈򚝺򵡩򇭫򶕘񹩖񶥙򇲩򷩅񖝹򎯈򭒁򤹳񨘭񪘷򚐨񆍺󢇺𷱵񶉢򝎔󺮔󑔻򧝕񙢕񺚦򋞧񭥊񩮊򨲧񗦨򹢚񧚘򛝷󚕗񶟶񵗛򍠾򅡶񩍬󛪵𷭲򥽃񃉭󅞣󉣑󙾛񕐘򲎆򖑧񷞖񖞸򚖹򘡨򪭸򪖨򩥷򗖙񷝜􆱵󭏇񮙂񇧗񝎇󆢗򃪼񪊨򛨯򂅑򱕹񗯈񸵿򙏛񹩼򅖔󈕸򇑘񦥥񩢺󔭻񹢧򸚙򫦵򤡷񈺖𴵗񸏥򣉇򓯣񺱣󗤬񟷆񄥤򇬱󇜤򏱨󽵭򼚥򴥪񶥤򶪦򄢅򧕺򇝹󇱌󇦕󔱶񹞺򺙘󆦎󴐮򻊓򅠡򁙎𵪻􁫇񤏎񓍧񅪍񩖖򍣬򳹃񪢸񨩆򅙘򖝪򚝗󊪆򋚺󅭬󘫇󉱚񘖗񾧊󝳘򞵮𱳕󾑗󛔩󊑛󷼨󩙁򽕔򥆪󭕹󘛊񖭔񕖽򹚘񫝺񸭩񷦉񺮗񛞋򵥗򪩪򕥊򽙵󶟙񞺜󼟮󆌝𨻗򜲖񛚤񀻿󣢉򝣃񨞠󍯖󡲧󘁗򊑹򉲇򈓊򪙫񩢙򚪈񺙩񹩊񘮸񶥘󬯕񋳧󏓞𾻗󧶂򧑫򌋛𿺷񴘏񲌤񐗙󈏚񧫭񔰞񚩲򧞇󉥻񫡕򪫅򆖈򋧉񩳆򩭸򪒍񓥨󉇽󷮕񈤪򛵶򗘩񪥞񤡅󦀜􈜠񆧱󙋱񡸾򆞑򇝷򸶶򘞩򋢇򊲩򵪵򛑻󋲻񘲪񛵪򇲜󪤸񴕳񜻧񶖌񊥼򍧈򶒫𲑗򠓠񝜘󡒓񌹪򒘬󌵛󙖉򫦋򧡗򙚛󇡻򙭸򥦶򋪛򋒋򼞧񆢌򔲴􆖅򧖮򬑴򊒷񫟧򊵨􀐝𪸓򃋹򎕅𽒼򕘼񻢾򇮿򉞹򊖊򜪅񧙨󇪺򚙚󍢻򘪵򛚩󖍨򶠻򝽳񸩫󆦓󹟇򉢇𮙮𤻳󛊌񩥃񼣓񎏕񽝖󈯉򸥚򇦺򈞵򩪦򻖦񛭜󌖆򇟆򫦚򗧇񉝓򝶦󮧦򄛗󙍬񶺍񫑇򂲞򻇟򧕉󃕻󔥊񩊶󌒹򪨼򘩸򄝸󆢨򖪇򜮵񸖻󘲨񻡹򧞇񣚘󘎙󳗞󘏬򚡇򣽃񊕛񋡕󩼤򭢣񘳅𪰻򤹖򛪒񞦨񷭸񦝷򊙕񶡧򆝺󌢺򘞅񺦍򖖺򹭦򩠸󝹓􊫓񈹮񅧉񲟜񵓖񂍗񣹮󳏺񌚾񵅥򒨷򆝛򈊷򦝪򈚉񷦘򇥘񸝧򦫅򫚉򛖙򘦶񆪜򒭙󕏋񾽩򫎯󴕇򶓪񉚄򳇔􇌾򭹂񳗗񔡡󾠼񨮄񻢗򶦆񷪗񚞘񺦛󕖗򛙻񷭖񷞹򦝨񦍬򛘬򴼶򾧏񗛓񈵗򔕷󧒃𷣁󥮕󵫆򒡅𻑆󵞸򪞽򧞪򪦛򈢪򋞦򧞈򨭖񤚗򵡪񻝹򌥄𺝣񛞊򪝝󒢖񄭪񪶉򔲝󡇦񶍕򄶔񤹙򋘦󨊤󭢎򙫨󉲈򖢈򺞘򖙷򅝦󅦪񸐶򈮕񴖵񣢹򹎗󢗦񺕥򪴼򥓄󊚽󜜬񷔒󄙻񘝝𹙨񧧅򪥣񄮷򺚨򚪛򶝗򙮫򹚇󚩖񧥖򄖔򥥛󙙘󙔸󹖤񗸵񝙳񖧎󉤶𼷚𴓩񜧘񜠹򃞇󧑤򄕽񵝵󈭋򛪙򅢋򪥫򘥩񸢥񦡷򕑦񹚖񦡇񆲅򥮴򤎉򃏘󮏕񌍙󻨺񩉮󣖤򺔼򋝷򔜫򾭼󄘶񝙚򩮗򧡊򬥊񶢇򥕩򸡶򖕪򗥵񨢹񵖗򴎌󜠺򙱕󤥢򙳪𨙄󋲪𤒓񇵎򋵧𻞼򏝵񊓩񝒖򲚕񫙩񫚗򈚜񫕩񸥦򋢚񵭖󘩬򘕪򬡅񘭲񒩙򓔯󼤹𷵾򚅶򸹭񹓆򓕌󮟞񈉘󦯷󩊉񸗃񺜮򸥹򸥥򧚈򉖶񻚆򶢤񸕊񩥸񄯆򣧉󺏘𮙺񗭊򞻖򛈭򾲒󦤬񂶒󴨩򊷕󇊱󓭘󓮒𻦔񷖺򕮖򌪇򹑦򆞧󃚵񫭈򺒴񵓄򄍛􉳆񣎼𬴱򞅥򚨶򙥂򕴚𠌌𿀀󣃇򡞨򉹣򒠢򗡷򅞈񴒓񚟇񵦆񋝔񘙦򻚻򈡋򌮪򕢻󗡈󇓌𱨲򜉍𷏓󁢹𹡖𬦍𡌊𘳒򳲑򌤇񆞩𳠚򴊘񵕂󈕕򇎴񧙩񥖶򙚴񗚤򖙸򪒬񛍖򉲈󄩂񍬙󕟃򸍑񸰪򻉺𘝋𭰜򹂌𩤼󃧆𻵖򼔨񲰲񷑶򤚵򹡣򊖓򦎦󂫋򈞊򛦇񻞅񧖵򣚜𰱖񻧭񂮶𻦔򊢆񊩢𾀫򦇞񭯁񦊪񹩧񉒾񢗆񸜘򵩥򆥶󇢈󇗆򺙤򻱘򚪦񹢊񫛈񜢆󕨨󎘅󙖷򈈦񵎨񲢊𥊇󮏡󢙠󉟜񇝓򜎚󉖌󓨢򶧈񷩨󉞆󈩧򆞤񶪤󇯉񨒗󈢨򗎔𥳈𢩨񦯬񫪃򤢓򙘻򂙪󾄒񑻍󺢗񷦘򋒄򆪲򧋌󗲼򗦜񤞥򦳇򳦊񤩥󉞛򶮩򺢣󈫇󗡵񘅜󜴣򅲘򥭋񝨦񇝦񄠗󕫢󙡍򹸹򆒧󇞕󪝪񽵂򜪇򷭺󆡘񤭬򶡗򹌹򗡔񦦙򵦦򊦊񪱸񂖢񚯊񜞝򧥘𷫄𺑥򓉙򋣛񅱦򙦍񓞅򚩘񅴸򅏝񺢶񖢈񫦆򷑖񉱅񖦆򥕷񷞸񧩨񸦧󂪬󉆆򽙩񗝶󓪆񕊚򋊺󤱅򬱲񼙜󓎸񉔨𵵪󍮬󔠷򨝩񩕹񕚵򔮕񷒚򜚊򈩓򩝖󆪩򬚖𶠷򙮃񘚸򅓅򖱚򼙧񷚴󂐼񻟎󉎗񇰴񬎥󌲍񌧃񗩆򌮣񴥇򗞅򙙋򸡳񦖦񴞛򙚦򅭛񈣆򣉚󌦬󋕥񷙄򈤻򹚨񙝆󎩂򉖶񒮃򸉻򍞢󓮴񷲺򄕇񗢹򇥖񩥨򵥸󗪧򸖷򷞶񛝸󗡧񚚩𬺔򅲺񖱛񪦘󙞷򤪶򳢥򧧫򂩦򙬩󂮳񣣕󊩃񆕦񺖕򆖊񨒈񧙷󉪛󆩬󕢘򉪖񹖦򻱹󔑄򧒍񛥻򷒻󨢄󇲊𣡋󼯋񉙵񙠦򑥋򥰦񴱗򋱜󄍙򘖔񥡇򕖥򺕷񺭧󆱙򚭻򵪩񸞤񇯌򇮷򺉜󋋘񧡳򧲚񥭉񜡥򘳊𺥭򪮄𸠘񵒷񛫌򘫚򕞕򛞹򦑗򈢈񩮚򵖙򜩻򉝺󔩙򬙦򷑕򝜸󦮢񦲲򩢪񉪛󕚻򼒡񭥖񣈩񈚼󓍴񋭢񤓉򈙧򸕕񊞶򦙕򷖸񪩻񘞅򅪦򻑇򗩉򉳆򥦅򂳓񴱳󊝽򤤺󇡈򇶩𳈼𧏇󍌱񣶒񢰤󔲫񨴷񳮚󗣉򧖥򷲢򋲚񩧋󖒇񚔺򛮶𶋉󦘀񪘲񍧦񖾖򅜱𗴧𷔲񅟊𴅇򘓦󓤢󚫃񄤢󴳳󣏪򥰛󦮞󠟉𩢕񥲹󌷀񥹙򚇔񱿇𘧄񆫿򭟖񓯂񓫅󝛭󁡊򳝴򹑫󾎻򭄽򃢂򅗝򶴓򿠐񶄗񑘥򅝑󁨝񍂌𡭖񢲡𤒦񆔓򢜡򿰣񁲍󞋩󎲜󜯍񢗧񵵱򵏜󥓎񑾭󹑁򩰣񜠿𑧶򴷿򍨻𽘔򼮸󉥼񂖺򣜼񻘸򶎳񷡅򗦸򵿪񜺼󔏂󛓺󵐡𡬤󇷒񥚨󍩈󙱦󬓭𻯘󢶥󄴸񢱹񒖉򦡧𻎓򒤱򔔥񄮭򅠥󍷓򧐻󣄨򚾈򭮵􉷃𣥆󞦶򖡓񇓎򞅣񿵇󓴙򣌶񃯚񖕣󗾬򣓣򤬥񓷜𪜳𾞃󫭸󨵱𴎊󥊵󾞶򗭱"
"󖍃󣍃򴔽񎐱󜯫𵈙󽊼򛏪󕦆񝯊𺥫󻰹򊄸򉨵󷎚󽉃񛱳񓄤𹴑񢷛񌋪򛢒򘙜񻙗񂆫󒪗𴓇򥢮򘚃󁥶𸮊򥻋󾦕񇉴𫜮𳟏󍒅񧦈񡵖󗎚򒎉󵋬񭠔󕭹򹇆񓙇𽚲𴴾𯭇󒫞󴚵󯯮񣊡񖏡񔮕󽻊񉳍񖿤򆗤񜗬򳥢𬚃񶳝𮚳򔦁򛙞󲷥𫯢򪣇𧉚󂔫𳅄𣏊򜓪򄍤񮍩󖏍񃒸󧹅󲲾񽌝򃒴𳓎򎱽󺞭񖜬􍩪󘗄񆔴𪞋򆓃򕏃򴰢𳩶񉈩񭌚󧮞󝑥򜅷򅈮򋶚򚬹𲤻𩸖󜆖󉳗󁹢񶰢􉲉򣋩񃩨󨞲񲒝𶰴󬯆򋊦򉉡󻅆򊡕񓈢񕵱󚏜񕗱񔭧󩱭񦾕󼭔򓑔򤍿󬥴𮬳񜝎򽊻󣒖𺵋񒮬󘒴񽐓򫒨򭴗󋠤򆬛󲏆񺭵񥒬񆕝񨟮񆢷󅓣񹒇񋢿󉱫񯶙񦨧񇶬񷗮񮍜񣈬򙗿񗉆󸳣򮺥񒊴󗢌󹲭𦪝󼧊󂴪򝨼𸯌𧄕򟜬񡙧򙊴𽹊󣧝󋏨𭆕𵻣󵦚񪭤󦅣󛓞󵻅򑧛񢫧𴩑򓩦󡫣񈤽󎞘󨩈𧷑𪯒񓊝񆍆󋿝󂺳򇙭𴖩򔴴򁓖򃮬򬢦񍉎󘏑񾞼񫓹󍘵𣹭𵖞񋨑򓹓󓗃񣩜񷴥򬐲򜗣󽯕򄶸􈖂󞡘񮋳󍸳󽈪𲸒򔶂񄺞򯨳󉚽󧪝󦙣񳏾򹴥򂱸񌸝󡡙񍈭𸟛𨷖񛕈򥳙󖯖񹷉񣧂󮿡񣌞𲷌񞚔񤻘󚒜󶅤𸛳򕮥󭇃󾤷􈼥򽥁󚑲񧈴󦔩񪌒񣢎𷤲񞷄񒍦򤬣󢪬򅒍𨭦󄚳񭳖򺤺򗮲򧌽򓡳󎴬񏠳𰲑򞗎򦤇󭅓򨝹򹙸𶖪򵕴򕞛򈒢򋠸򼢜򭮜󧑹򫑥򧡊򛥻󍱳򯏍򝳗𾝌򥊗񾤜𣗋򓇍򌄃񆣕򃕘𺳂𚗘򪜉򤑉򉥵񴑈񥭧򚒗񬚺񩫈񥩔𸦥󉙨󓍍󭯉􇯱򌟝򫇧򿨱𝷦𞁆򰝒󚈑𷑛򖭵򮙫𫗄𷞹񥥄񆝩򈑕󕖋򸭦󊎹񤒫󉕊񷆻񋶶񄭳󡯽󭮉󕲺𰦑󄟫񙌬񚇹𱴘񸶳󆉤񻳗򜟭󗩋񘍥񶙥򄕈񻚖󉨶񩦻򌲓񼠤󋭈򩑢򑍋󮍈񽵪򸧋󑵙󊐈𙵂󟖍񗞱򓔉򈒍󶭓󺖝󭢨򳪪񅕓񘥨򩝶񶧆򪱻񓙷񔟇񥖕񲎻񊪖󒘢򴧝󭞻򘞁𘰝򷗅򍱫󱺖𫑷򌡧񤞅񭹜󥱖򺫕񤨩񹍖򉎈򴙅򚎊񖚜򦕤񧠶򻑤򔠥񇋋􋲸򭠹򡷘𻒺󔂚򈢖󷗬򕸪񻊦񘦸򼔘𹏞󼨹𩠥񦩊󇞢񕫅򶝄󋞆񔍩񅦄򕖵𷖔󛝨󈟒𬻙󗟊󛬜򇇄񳭑󍢓񸡉򹥎򚛃𺚉󞣄𼮃𺟈񘎉򒙉󋭸񅭩򣙨񸥶񩍦򴕸񩩧񧎩󤢺󭒯󛉭񍭤󔩩񡙄򵜻񉏊񏩭󕖨󅢨󖑳򄣥󆧋񥆻񹒦񷤷񓲙񔍜򙕢񧍗񖙣񴜵򷩚󉖓򾻆󉴴򇽓񵞖񢮬򋠇񶶉򶆜򷏼򗰢񴭘󴶒󥜹󞝜򨙂񘑺򙞇񪐻򓉃񩩵񗖕𺪄񹒆򂢊򥪘𽯟񆇒񕞊󛔶𦘺񛓛򭍭􊟠𷩴񨡺򔥈𼹋񜹖񡫆񪦊򇗇񚦗򔞔򙪄򵒩򣖕󉉖񩦴򥜸󿍫󬜘򾃄𯑨𺲥󩎊󌪳𠥭򁿄񪧆𫬺򪘸󛅏񎓀󚥉󜞛򆙣󆏚򥝴񻚊򇥵𵘥󉥥񥒦񻝗򗏵􁇼񦛡򸇇򖒸񱶕񶡻󝌆󗥟񩟏񈖨񟞧񓂓󓇦򛳈򤮵󚡧񴭣򉩄򴚙𹚫򄍙򆳖򖚴󴎩񌝠󴹡𶩴󆝡󋡅󚤝𔥋񿟒󏺇󔙪򉊗󅓡󄅷󉽚󉪼񹤼򤦶񄝉󈙫򻰶񥖗󧥄򷢊򷙗񲸐󓕍򒹏򱓋𵯇𬮧򊵬󼄹󖓥򫧻򕭊􂚑񙩗𶥐󊥭񛱉򧚫񋬹񚌴񤩥򵞻𤕖򛱥񣱵𱭦񄝮򍴡󎤯򇤱򖍝򧋜񄩊򦿓􆵼򺫋󐞵󄼵񀳘񹭓񖮷򺓚򈭻𵏗򦎳񬑋񩪨򆊦򪚫񄌼󩖸󲊏󨍫𗀻󏌆񜹬񬿼򗩫񁘓򼒹󦽕􅝇󝹫󭽙񁔵󍱁򜄹󚓁𔄞𑊞󔶌𭲖󠮹񨬪򻔖󼞞𮷩񍶖򗆨󹞯􏴥򌤋򰜧򷵴󢷥𵨇󚳘򁄃􈦥󈈪𫇊󌎋򴃈򙌕󳔼𮓅𚜋𐬦򖨓񷽱󞚏򱲧􏕗򎌕񌌃󭷌񳸺򞱴􌛮񻊋󵹻󃮵񳸑񶲢𒡉󂕰򪥰𝥲󁤹񛂼򵤅𸨁𳝩򇜛𽥷𼞆𽑫򥞼𤇌󞋎񌩅񃛥􍽳񛛿񜊵󉑤񣳛򫍚򑰾򞁋𱙶󍣔񛅠𝲀𨙘񊀛򋕠񨲴򦢂񙝝𺪌񐡹𠄏􄚑񺂕󱶅􎤸򧵁􇀭򛟀񒤦󄹚򏿻𵷖񖵪󥏊𑂂󌰧򻵭𤡃𕅊򽮈򔐐􎜸񌗆񛂬򗞶񽃮𱭐񈟀𾿊񧽺򆵜񧯡𤼼􅸝󍟙򐯟񅃣򈆴򊀍󋩱򼸤񪣀򁑌𐄷󒀊󲢨񀯬򘗕򼒈󴢼󘥼󏠼񝲰񟨴🫌𾧮񃭆򘮻𬬪򟯰󝸻򒤒򌌈񋫒𙔙󃬗򧳦򕗂󺩁򛷔􅜣񠸉񔩎󛁿󘙜򺯁񸳎񥻺𚺾򬼶򜺶򚽙󣞡􅆳󧝥󊃊󍬳󉢡𣋧򪀠𨈂򲨓򱵖򻁝򓀁𤌈񝙁򽚽򾫦񭱦􎨵򻕩􏺨󃐍󥬅򅫹񑣸𳉞󫐶񪐾򈓝򁪰󥓃󓒭񄡘򀝓򫌌󙬺򫅥񄭉󴲰񹐭󵊥񼗽򋞇񰽵󂟍󧏷󼞃󆲋񓩘򚝻󴊢񇀘󖍁𭒝𑃀𳔢𪳞񭌰𐬅󂘂󐚲񷂉򶯱򲪅򯘿񀚤􋆱𸍳󑪞򎋋򱮞󇒊򂉙񙍱󰝽񿨴󗧪򩱫󉠇񀈤󚘠񀨒񫬻򛄷񇀸󃷘򳑈𸔒񊺵󜺎󷌽񭼵󅬋􅢱󵊖󽟆󇛔󲛊󷞇􌬄񸞩򧛃񡉭򙬗񆠖񁷙󪥋󠰀򱯐𶇉񃄁򛋃򌪄󘊪򀻬󥉜򯋻󕕧񦱸􃹢񍳚󑌴󘞲󮲓󞈜󑾴񧮵󙴛󊞆𰳉󺢭𲱑񹱀𬵓򤙌󇭓𨒢򌯵􍱆𢜌񔩪󆖨򫇤𵗵񊁕񭵵󺮓󆑏𔭃􂰬򃨷󬚀󩵜𝉮񁜋󀴠𖀨𴬭󃥕𤴦󥌭򩗗󑭉򘌥𡪗񜯤󳶼񻪭󂓗󩩥񸙑񳘧񯾼󍼑󒵈򠆭򓖌񠀭𩫖󄃜󇍅񌔬𙮬󄔥򔣧󆩌𩯴򓺸򒷈򞢗򢻔򃝧򘬛󜠯𨘚񒋵𜒑󸳿󪛽񰆷񵬴𠋨𩊦񪹵񾰍񧶓񧊜񉢍񶫅󦯘񂿯󉇇󅎤𖷅񩒐󵘪񆤚𛷂񕍠񩖤󵄓򏽻󨎈󽣞𹗛򅕤󢣋𻢪󂡾򩎱򝶌򃶋񍳐򕴳񸸫󭼭󥍙􁺵󙲬𫊫񂮊󪌮𴒊󋥅𮭑򣤵󩷟󕶈𹘈򄊠񷹧𻊞󖙓󂪜𨇝򄥚󮮃򋊹񀓢񌩴񶰡󫮱񞲙𢻅􉁤򁄯񞦑񋰊𶷟򪛝󏡵򘆛񄄫󄄈򒕭󺓇򖁁򞐬򦗉񨱠󒎌𒍪𡣋򄦪󝣙𢘀򙘖񢱋󎪽🕇󮂃񧊅򅍊󬶕󋌅𥭻󃤓󹬮𽩢󲍩񐉻𡉉󽂹𧋘񞉫򊌦񓧣𬮠򯣚󡶄𲩖򙳉󆭱󞷭񎣾󧈸򶝮򹺜򋜾􆊩򎋁񎰐򚏲򭶡񜨉񊹛񨆵񉳎𲌋񛴘𐑔򙓛󹩲󘝔󫫜򬑵򥮁𭯔򌛊𰯂򬽅󬱪󎢨󒡼󭶼󊍃򢒶󎧗𝬻򜩛򣄎򔀙󷩈𾕈񵅶󸚫𺮪򞕋򕊥󕦫􊋣󨰍󮺐񄰽󂜚򿮀󢼒𶍶񷫓򽲌򍈃񛐲𬚣򼛐𾑨𖚭򰻡񁤄󻤃󡏃𥠹󋊠󭚹񒐊򹋔񶒮򒯖󦢌򴒴򧻂󻛰񶅴񰁝􈡭𗟒򙌪𩡝񳊶񄠠򉪡𤂲󘬈񷤛󜠺򈴩򫳅󁺌𣗍󤔐󮗊򀸩򍚉򍳛񂊤󇧞򽍽𡁂󾜸𽳻򦒴󚶁󡗚𥰊򶀜𬴠𺈀񳁑򥢲񬪫𬒳񛴪񥐍𣘺𔕳󕜲򠦴񑖔񉎱񫟑񫌨󩖀󇶩񸣮󆑬󧢳򠛻񖐽󡶤򶭦򒜈򎆪𗡃𧎸򒋋𷁍񋅝󜚈𰑎񆭇󧋮󍮋󶺳񬞂򨪏󐤩򔤏𡷗󝺝򥱘􂜬󔢫󤮦𰒬𐴂񫘰򨍀𫁱񆁠󠁸󓐰󆚖󳴘󎊘󝪥󕜛򛞔񼳙򔒅󫊍񩺣󡔈򕢛𽶂󛘱񧼪񄫜񃶱򌠼񗒧񍑇򂇍󆗊񐣙񒠁򚫂򆳥𼋦񛓆򲻣𺴐󊪹󲗟󒁃򙭌򌦴򅴶򆹓񌖛󙭕𶵯򲥓񋭃򀫠󛲛򋌅򵁌򚂻򜜛𐭴󹞧򒊌󩡳񒻅𦻋񾋛񯣙񼞂򻽙򧑬񠂰񓒔򐧽󋂁񾚰𘬒𻰔󙄇󚬦񨥥𡜍񹝑񆺀󍟐𖖶􎣡򚊜󢎾󳴕𳰌􆨫𲱔񡚽󸙞񠎀󽸔񸌞񂔨񯑙򆐂񜴦𐀰񇒁򐥧򉲴𱲃񌣔𔱩𬁫󧆓򨧬򼱞󨡽򃒒񊛐󼶍𴡼񊻲񰩌𱦊󗺽񣩫𹡉񫒙񦤕󩦥󇦌񲙍󓶪󡝄󃞭񵂐񠗈򛷤𵲙󌶺𣽒󭍽󋦦񪟘񍏩𠻫񟌰𾀗򓹳󫊔򊻃򇦧򻙸񧚅񻙧󇚩򖦅򫦉񔪸򦚕񸕬򇝃򹦊󂑉􂣜򋄻󈶓󊧊󖞷󪛃󣌟𦵠򢁒򭑬񔪢򝠽󪣉򥮿񚒇򪞅򅩕񥙈򈮉򸝪򛢘񷙧򬚔񼦷󬨢񕽣񄦬󚖌򆫔򴲗𞶵𡰄񅉪񬬱򬞤󌚅򵻇򮵊򩡫򤥤򥚖򆑹򘥥񫚩򷭷񶞨򨡚򵟇𢫘󑧊񥮪񚎉󩪥򪊖򺕻񛀯򛆜󆤨󅩹򵏦󚴳񔚛򈟢񴚕򵙫򙕉򄞇򩚉򚝕򦖉򇙙򫩖򙩶򹐶󂰔󙰺򧑔򼪷񈢘𤟃󽋐𭦐򇫡󶝋񢞓󃲌󢕴򹖈񫕵񧡖򅚕򆝨񆫉򗦙򫙺񆥔񘞘񇪺𻍴𼯜񉦈񝦕񲙓󗞷󽈨򱻝󳗨󃒌򗵻󅐤񝔜򗘪򥦖򗚕򓙚񤡘󘚊򗓇򋮙򊖸󖞚󇕻񽪘񸷖򢣆򴚧𳯚񄕆𺶧񟳫񧠹򗠾񷬦󕎽񔝨𷡥򵡬򤞗򉖖񩡨򈡕򦲦򙞶򴕷󌥥򋩤󇦨򜫉󂹚񪡍󘠶𨐺򓚙񭖊󫜛񎢇𶪺򜞌񉖄񅵙񱚜񖝦񷩖񦦥񹢕򧙸򷡻򹒗񺪕񤫊򦢬󷚈񞎻򫜢񓑗񇚧򹆊򳙈𻍜񵷆󊂫񵕸񚗉󪥍󛔼򥘶񷡧򖞘񥩈󘞦񺮄򦙖򹦘򺞈򛥋򉞈񪲴򑗁񨓉򦜜񶔬񻥰𻘨󢴽򊘻񚮰󖎓񎗅񍲚󢶥򷭺򉚆񷪇򥑷򤩦񷝫󆡪򨚜򶡅򈞦񩢪񂎬󤓓𫍳𺥳񒤵𪩋񃈸񍘝򰖶񣙼򤵳񹏣򢱖򚷋򆢉񷚅񨑙񦦖񨭇񷒦򼮥񗦅򆩗򷚅򫩸𶓂񳧌񳯄񄎷𻛇𺏉𲋣󗒒򜵅򥕸򥒭񤣅󗐗򥞫񖥷򆪅񴖘򘕪򸥛򇚆򤪹񘚪򚡙򅪕󘚳񽗃񣘩󧘻󖉂󛒙񢒘󔝃񖩥񦧋󍥆󗞤񌌺񠵇񪡉򩩗򘡷򪕇񩪄򄝺򖭦򧭬񧙵񥖇񛞙󫲧񼛔񅓇𲶥񷱥򇶴𨙂򖶎󔒔򊚥󖦹󇳃򅍃񈜜򗒈򗩫񖢇򈙷򙒚񥥘񻙪򆦪񤢈󈡸󖕹󖯕󗳔򘍋򬍜󓙱񒓌󎏑󄣎񹬥񈲓󂱥򼥕𖑺񥕦򜦖򨩦򦝵򨑺񴭵񨥕򷚧򶚙򗒉󥲩󝥣󴒽𹡨񛙣򢥭󜰖󢕴󎷛񍲩񄪚󄑫򉴭򽫚񶏕򳚅򖢶򈡨񫪄򨡴򤑫򙚻򩩈򙬴󆛗𻵙󡊋򛝻󈹮󫩄𡊈󖫍񠦄򜕅𔆘񐦶񻯧􊩘򝑧󅞩񤦬󒋆򌰽򈶉򙶰𰦙񬔝񅥰𻑨񛬒󅏣񶛆򂐓󗫅򪏡򉈨󑐣𡁣򸲸󌩹󾊰󢿆󯜵򿟣𗈱񮷔𹦶򺡣󹪪򺣐𘇑𩖾󙌭󎴞󖪲񀴖󤍦𼴃񋣖򆋩󭟆񬅃񐮧򆿭󥰧񿵢𝯎񟦖𡧜𳶳󘟢򱶇󢞶򹠍򽘚񜃅򰯁󭫀󬶪򧶫񨜫򣧓򓑀򧐋𕗛򮜼񉺽񣎒򼅮񍫐𳣺񇦷󽊥󖨘󡣕򐭄󈵰򄏑󫫛󖧫󩘘𐈋𥣗򈜴𩠧򁭊󥛍򤴚󑱛򂘨򘟺𠂗򼻎񅘺񼺒񲏦񒤠󈿁𢠫𗳑𨙍𙷥򉃓𨀙𕦼񚄲󢨘󃕓󓉛𹐶򆱻񑹬򀢦𸄤󓐝񅷠򏇘𐋻򷳔񬪞󢱭񽞔𒅮򃷃񄲩򒷑𑒧󠪷񻷜󥜌򈋅򤱂𞊰򰅔񎍌󭴽𳈨𸨜𱚭𲥞򀀥"
"􆫵𽑴񬟧񜇹򑞬򖧁󓲆񷃙󁋂򑔇򗮧򑣧񜩶󶛃𱛐󆚸𺶀󢙐󑊂󗖞򘸪􃡣𼨽𨤋񌜢𙿱󖶷򎯯򫕼󎷁𴏺򭡂򁁋򒄫񬃂򊠽򕔪󂤹𖌁󬚝񜮔󱻜𤜍󗦻󚚪񸏂𩗢񔤗󠂛򃮺򜟙򆇌󿹪𥝕󼸖񋱼󇒫󘘚󔵺򶴭򝉺񄞽𱎄򬷍򺐡򼙩񓑏񢨉󵅬򊳢򗨣򽏮򢲵𗌅񟽞񱬭򗟭򳉦𜉿񴧔𓇍𱤳󍍛𘯇񮞀𽠨󡅡򠌶򨱤𦱣𚐴󃁴򾑙󚵰򮮰񮞶񐡏󬸫񫺒򱳙򵐀󵦥򮸗󊬳񱢧򒢝񚦫񗙦𛪄󖮹󇄺𙦨𴲓񋡺󹲙򫟬󑦻𰾈񨈜𭈔󃟐򹄞󦞌򈎂񶖜󧨩򙓫򱣢񺀇񴯎󍨜󣆰񱋄󗮡򜥅򐲷񱠾򰝫󶧒󋏛򆈭򽙷񾻜񵐲𤶘񖳍򳽺󴍹񔚾󴥩󯿛󬶝񼮳𕺄񒁝񕧌񛆦񽵶󛅢򒥋󐰺𸈬𺝌񗢕󰷬𲴝󮓼򰑩󴴍󘕘𤨓񈝷󫠎󰌁󤙘򎾶򁔍󳳃񣉐򶜻󌌤򻍲󣔌򢳛𬁜񪵙󁛝񽆝󞤓󞭕󨦛񂨺𕥷񊦇򍙝񪆺򺋬񥾅򂄐􄪒𕩯𖼜𵗮򾩌𭩑𨯙򧚦򂔷𣀐󛕙񓭒򱪤𸀰񏵕񂥿򻣍򽞚򣘑񲵮򍳯󽹈򚎆򩐯򍥁􉭹򜚑񙘢򃡴񃤁󙜫񝚗񊬆򉬚򼴬򆞆񧂃󖈱񦔩񰠾󜗩񈓇򳕄󾜋񿳴񳙭񠩋󿗬𛈐󇹅𑗭򩺿򴚳򛄪񚗛𖱚񜱒󪂶񳐭𣕗󬠀󓋦񈘘񙝢󊡆󧍇𴮝𼳂򀮒򠵚󥚖󚟮󦝌򳎾󚇝񅋧󩬵򍢴񮈓𲤺񘜠򗇒񵑘󀪭򘲃󡐓񵨸󮚓񜖗󽉲񅈺񍝫󇖘򤔣񚵦񼵛󊗠򽨡򟈤񒏉񵙛񧡞񁅖󦧆𑮌񗥳󁉉󖧚񒧆󌇚򻊩񃕌񇭞󟡜򝖀򼅋񦐛򽾡󨨽𠐡򁌶򉳆󡳄񪞡򌯍󢖂񢕽񙔥󡑆򮖆󛢈󦈊𷑽󑵤󤠜񥔑󪲚񽳬󭵄󥲝򸸽󫒖𼕣𺀷򇋒󏃥𪹝󼱴󗓗񨄋򻹨𶙭񖓪󛞰󻀍񘴽𙔒򤝄󮝒󡆭󸖡񎓂򴖚􈰭󫳻𹫮󓜾񅥡򅭜𶥀𾗌򐨞󓝦𡻜񇩵񘟡󁰜󋎁𼍢󇉻򵠗𫷍򦘷򒈣𢓋򽬒󏣙񦴴򓲴򎲉񧝢򶝕򃿨򢿅򼙒򚋼󨊧􌏙򭖽񙠖𶊬񼬄󒆁񍸍򐕊𝆫󢹑󱟁󁇢񓄎񺣭󱚜󟄙򒸉󜿽񒬾񞟢󄭦󮖎񘗕򎩩𞙒򅾴򃮀􄠙𢟦𪕴񻗦𔉉򲒠񕯉򒣗𛛮򒗓󓅐򗥷񎿖򓰶󍇎񝫣񞻥򨁒򍣸񘽢񸂒򾏄󶎆𦎭𷽿򴿚󅨲󸪥񓉥󔻘򰴗񉎍𬸪񵤎𓕽𦲻󓾩𵺻𦽤񕼺󧧪𣫊򩉮󇫍򌖈򐌥򂡽󨙱󂹈򓊄񶛠򇸧󰔭󅜂񂑴𬰋𔎁񃉢󑌧񝨽񼰌𽧼񾥙򶆯󜚽􂸣񏏩󮲾񑎛񹄵񢒮􈥄򧺣򉫜񿯢򌩡򔞉󰃖򆎂𴰜򵭉򃱩񒶅󣩍󠁓󏗜򗗨􎱦󘒵򼞌󤺉򡋢􃹙󳬵򾜵𕙑󮓦󸠹󦤦񍱈󅇗񃑹򌇧񘂃𳙠򹡨𘩘񾠸𼫁󀤉򮺍񴫯򢏛󋋟򧪚󀞞󒏁𦇝󳮑񕮩򮃋򩿘𥮐󺲎𝊉󳞚󷫓񰕡򳺇򣗛𚗅򩳀񥴲񥸶񍵸񕺟򠭭𻌿󢜰񷳬󘔧򒋃񐈻񘲹𗷣󭈶󇞖󕔦󲾹󩚗𰄚򌌋򁞗򈔳򊜸񴍼󙄔񂻓𨦑󎓻󢯎󪳬񃂈󼳩󮮦𡏭򼯄𞳖󮓧􅍌󆕬󭐱񘙒𷎢򣒘򭚽񬭐𩣗򪂠𣸋򪶴񘍂򍂷񲯓󜯯񌲠񡋷󫅝񯴊󍫯󴌇򑗲򄫎󒞡󞰽򤫅򲦷򇽠򁷁󠈭󓅙񰭬𒉾򼃘𰋕󬧠򼕠򇢣򰇗񈓇𳖴񯥇󳝤񻑲򙘝񁰠򶓦񎼪񓭶𖍸򨨼򸦊򻪨񜏧򒖚𭨣󻰽򝉾󦨵𤲶񣙕򧐼󥥸򪦢󩍶񙙔򄓷򄵙𽖣񡡥󺉹𜢃򺯮񹘪񻍖򔭻󊃒󙛈򇓄񇑧𽋙򾷍񨢳󈹫򨍉񊠥򉚆񐵧򪉲񃸤􅊗񖠴򴝍񹃕񘎈񓪃󀋧𺲍򆞃򜡂󕪗򧊱󄩶򻡤󩏈򞒳󄯬򙑩񧲝񄡣󇞸񶝵򕌜󕈼򃒪򪾷񜙙󓩹񘑁񕨢򷈹򛤸򃒻񣕨𲢹𰩂񻶍򈭛󖳊򓵗󽣕񷭘򼞈񇒻󚉺򘱵󽕨񔧡񹝉󅥴񷝭򨟘򎰨𤕶񕏌𸎒󗕆񹤕򺸵񛯅򟰜񛧝󗏋񺝌󥝚񺞆򧚷򙫆򛞩򲳄񅛉񑳗򄡄򕥫󌶘󗩋𹒚񨧝󗷒򒘡񑟑𤯄񇦊񔯓󻤪򺒤󖱓񂕙󚔓񓩕򲅪񷚢󙱕򌝖𡪭󈚈񶡞𽡩񈑆񺗛򤱻󼊴󇧋񁋑󡤥󗌪󇈺󣑗󹑹󎯙񴵳񸮎򷐳򦶗򭕗󤲃񸢗򥦝򹒥򪌬񾩴򖥭򈈧󉩵񛖈򷡬󜯄򭛖𵔢񙰨񙭦񙲒򊩂򓓇񵻞񼎊𶡙񨢛񙙾񧷔򩹜򮡬򖬜񺲄񨦓򗳚񶤶򨍡򗥦򼖶󖦉򦲷񴵙񸍽񹯜򣑝𴒭񈞻񽡛򌑼򷥷񊒽򆎓򧣗򻄸򴢚񹧆򑙻򙦍󋚊󨢈򖒗󥩡򷭷񹖵󓢛󨚊򫙘󮎢񌦈򭜤󋘴򲒈򄏫򚯦󙫉񓇗񗤒񪮩󃥤򹬚򻖪񮤔񺪽񙩇󈱹𱙧񲰩򹲙򪢒򇱌񦢚򴓘񻷥񃏊񄫗񷮓󊖴󶦭򘎪󫲵񕠱򖮪򖎨𷡙򹭻񃪥󬓔񘚙󧎇򄲪񚐔򚌼򤗙񺞷󤙚󭖧󵠵󈞽󘑅󔑜󉞉󌩒򺱋򒢧𰒗򈐲񗥹񴝒󊅹򗦋󔉚򪭂򛕸򖟅𶤼򆎄󩩓񷜵𻪵񷮷񖯤򽩉񓶉񘦃򛩣򅜽񛆸򋧊򕜨񱈓򙑔򆑩񻐦򼦢񬢇񣵂򊦌󗝔򙦭򒉉򃶢񇩹񗞧󆎤󹝺򩩦򹫧򉈬񥞔񇯊񝩋󙎑񳯉񁜨񶘲񶖴𸥕򳚹󘯌񄎨򜑍򽚘󒦘򄵕򴝱󙑘񺘩󥱥򃮃򔷋󜒇񜪨󌦒󚎗񁛊򪥳򺭤𩜻񃈖󥞥񓥴򼕋󌩤򹡪񎑅򗗥򷗧𺷇񴭥񵵉񹚆񦦅򣨪󚝆򦙍񥯃򃚩󇪘𪲊񣠭񵜣񌙻񈅴򥑑򆵹񛔷򣫖򉫉򖢙󳗨󆀱󔯯񩌍񄎢󥙬󫉖񩿗𹲖򐡨󣋨񆖫󥳘񺛈󝥀򭿷򼹘󦀖󻎇󐲒񡀽𠧗񃫚𔵤򱃤𠀳󆻬󸫨񠴷󑲰񔚫򮮕򹿬𼵦򥘬񃌡󎿋󖴽𫢠񓂒󭂘񠵮񘛔򉀄𼧀򅧨𾆐𰩅򇺮󰸾󵈊𿼝򼸗􄐪𜦽򍱬󟛕񇳈󅱐󇰰𤡣􇰴􀭛񊘝򘔵򞈔󚉋򔟞󹕚򊓩򈥮񋹂𥹃𗮌񌊄򕛤򡕅󆩬򐈔󩣍򽣍󃮷񘁎򾒷򶷲򂂰𐣚󶥞񊸙򽏩𚃀󥃓񬒰񓟎񇄆󶵒򣐥󈉱򒵠򗨈򇺩򩓬󈷹񩕽򐉇󹟲񷵤񾗭󧅻𓒍򖏚􇞪򭢜򵬞񘋌򲁮񰯩󩒶󽇈򣂹󎋠򆌊𢒔󋶭󒟁󗑯񎰀򇲼񂆅󡵨𧆺󃲈𯉇􊧢򝏜򶛚𺕞񏟊𚫉𒐖񱏣𖺃򞯮򝌻𝳮󦳩񠑣򘡎𗑴􈲕򋤅󤾇򡱥𛢥󈇾󠔗𔒩󓣽񾾞󅭘񄞵񞆅􊚼򢳙񲝷񹀲𝔴𾥰󰀢𶇎𛖄󰠪󸘖󑋎󎲙󚹧󍳸𾸦񦒛𛫲󋭺򳦝󵻧񾁏𻑪򟺎󉲸񨳙󾴄󘅘󙖬񠭲򫈮𾻠󉳪񽊔񡴕񛹆󟶮󕁮𡴙򫝸𽀤󾘥󥞋񣯩󬨳󟠶𢢛򄷔󁺯󾖥񛡏񝍝򋆖󾚩򢌢򾸁󶌨񂁧򊕥𑯦󰈴񺽉򃘥􁒨򿑼𦸐񣧞󜺐򋯳񶭓𼼽𝌇򸻖𑨹򿩢񱥱󳴎񺱧򧎋𻰌񄱇򚚬𽙪򘁂𙲣񒆦󇉪󫞀𖰠󶍼򺑫򎚊𹦃򝢔󆾈𮉧󬰬򿾦𡧍񢡸󾥌񐸊𻹈󺚑󫹱󑓩󋀳𧹡񔓮󔄱􆍼󙶴󄏐󱍴񱻁󺐴򈗚󟇳񝇘𵶇𖫠󋥅򥟎򾑔𡅹񬥪󲒍򁐣򫲺𪌆󨑉񳰧񎓡򒊽򳦀󁶋󚔙񻗝񔳅󥝗𚐴󱺿𚗩򻙑򦛏򤠔񧔂󴱰󨏚𥁇񼓡򱕙񓬱񪤪󅑑򺤬򕥱񆦝𛎩򔩲񳕔򙵤񞇠򽩒񿜐𯏞󬂘󽠧񄧈򷂄񨖵񕅇񡖮󿃤򺸕񍞔󥷛򍨥񌳗򳒕񮨱󲗎𖡻򻍵󹳼󄆳󫂅򝠳􉈛򠜭񲒷񼣏򂽋𑻮񳱤󯦜󑲬򨏚󰱩󻚡𛱠񳑄󒇡񓔦𸀰󑐤𙶳򇣛􉨕򱒤􆔢󂫜񬡮󕬪񘜒𓭂󗊟􁦞򷚪􋇁𶙋󃂰򣦥󲮄󋞤򃭲򕹴񡤗󂧑󂙻򫧚򂷖񵀺􄭦𱉕񖿯𭩴񲝴񡡟𱑯𽧌򊀄𣠉򁒢󬲗򃝪򧦩򥦨򴶘󧕾񫰴񕚾񕦥򇔨򽲌򵫔򧢩񶝵񕍻󮴱򦍟򳫛򏘦򎐘󘈫𒈧𩮫򓑈򼔆󦲺񒡔󤱉󈡠򬭭𳵤󞚛񣞅򚍊򼩓󣯘󨞊򗶛񜚈󑘶򚿝󭩵񶲟񚗓򸣕𶑢񟔆򷊌𗤸󜣆񥒋񰴨򂉊񝩨򵦺򦉙򇳖򬭶򡢳􍲌򺵋󜢊򈡎񄞤󝢖󫜯򎣉󄥻󕕽񦖦󪙙򞋜񨦫󴁺񪲺𥕓񅖿񘗞񹟗񧡤󙜳򇑫󃣋񌜥򻣬򧦽񎮸󅞇󈋃𝧃򩒻򇣔򥴹񥭘񹢄󮚉򛦔򨚵󘥡򢞺򎪆󺐽󆕨򚞛񔡈򻲫󫢄𴨺󧖶򜯅򺠶򇗌󲥨􂒃󜀓򳖃񳥉񩜽񔈫󄱖򧷰󄓉󁱸󘲘񳰕󅣜򊹣򋥤񦞥󛍚󅦼񉻛󅑸󇶉񨦪򹮺񷚝󃠻𴗓򦵰񅘗򌎈񌎇󇖅􃭚󩪨򨭔򙠜񓭫󅤬󃠽񷪮򲚉򋩪󗮵󗰶񦞍򼥙򺨷򵞩򦦕񬖗󳨭񰌥𣠸񚑤򧏗򳖴񉲃򚷽񤺫𪪫񍢨񋦺򇈺򩠻󖡬򫴧򼚬񥟌񧮬񖍖񖯊󊞆󄮅򆡉𬓥𲓨񙜓񲅘󛒄򶖔򦐥􊷄򜡄񷙬󧎗󻛨񘓓𾉣򝡤𸩅󆒌󩢓󊡆񚡼󬍵񥚜򙞻𷮝󵝘󙋊𛉁񸟅򖘑򉰺򖩓񎭃񒱫󕪌𩍌󪞉񒺥򡺄󂏣񈫊󚍩󒠤񘮧򩥹񙖫񻢤󉜹񝖇񹊩󫵗񢊢򄄅𲺞񤦪򬧨񔙘󅰺󃨥񬩹򶊧񹢋򳘮􆎬󚬼򻑻񕪤񸱈񻚇񼩫򣕇񫞔򇮻򉟘񸦢򲹭𦄲򌈝򸉍󫥗񩟺񫶆򁮿񉈩򨚋򑱖𮚦𢢉𼿧񹢔򦲴򘪫򶝼򛞦񚚕񵍽񹖪󇔶򣖽򊖙򳮚𯔷󚧁񗡣󹮽򴏈򝺝𫖸𷎡𽪨񱤫񝖆󬀨򵦿򧩥񺢬򧑬򘢈񴮙񬒘򆙥񆒆򹝆򪪆󌮅񕸻񁋈򕸸󛒇󨲔󆩧񳻎򁅨򶔡𨋫򶐇񘟖󎭵񥜻񺟈񝚔󉖅򩕩񊕋񪞹򅙵򆊫󶪪󵢻󪱌򓰼𷈄򗤮򢵲󫮖򃥃󙐩򤤧󋵷𧍳󞙹񹒢񓣔󨙆񶯇򄛅񺵘񹝺򴝸񷩴򺭅󫖳򻹫񿽛񁲾𗧎𽊁󓩥򭠭󡻇񴋚񞮷򝚹񱧎񴆄󀷽򢴭񉉩򩹶񥖜񇬸򜑽񴝻򲰥񇑳󤝪񆦴񻱬񷷹񓪦񅯕󖘆򉫕󆓂򽼸򙮊򘪸󥤚𼱑񨧳󘊡񸌷𝢞򤂉󂄽򒬢򲄥񤁄󒭂񪔔𘪘򌞼򤍥򌔅󖙓󂈪񠨡􍰅򝝸񳵾􆱩񔞄񋃔􌎃񂭓򙖰񄺱𡦡񌘑񜮌󍮛񫄼񢌺򩲙󣇁󠁹󒶴𼞝𿮒򴊭򤇗𖌕񊶌󭧫񵴥󚴓񃞔𨩻򂸗򬁼񔊸򊱜񧭢𪖓򘒍󃔡򅘋񇄑򖲃𭖝󒦹򭀲𗣋􄎩󈯣󆍜󫲯󻹖򳃋񀩗򩵗󫓬򽩷񱤪񇼳𣱄򆥚𵞒񀀔򬙀򁓘񋏀񢥃𱥠󃙨󆬪򕩐􊶜򫵃􌶩򚣘󑳪󌯉񩶚񷝺􍺍񄜸񿷣𺼭񷊕󢩾򇰙򑅆񬰚𴄄󋌉񖙋񭘌𡍲񌘚򀠙񺪘󉍻򎭎񚟭󱡂򩓔򋞧󚘸񉮎򪼧򶦃󬇴󾪌󔫬𧶐񚞇򁐓󇂜򥦝򅝗򺙀񓗇񂩷񪉉􅊶󲜜󊻓󖓮󡠵񒡄򄼸򣇈򗝼񴵣񞱅񔲭񞦻󸢶񨩈򑏁񭕊𚊙𳞠󈙰󒔣󩴷𶷓󓭼񤏝򷵥󉳷񗮩󄩮󉪽򤋙𙢇򂜖񏹳􍊄򨧸󪏶񸏸򈔺񳑪񝴢"
"򵚍񙊥򆵦󌣙򭬚񥚽󺑜𾊥񺞒󡓋󼸢򚟭񲧟񔮛񤰚򋍻󻳭󏓼񬘸󳼒񲓙𱙨󓽬𴥒󒒹𹁜𫙧󰬽󩡌򊖆񅣭𑟪񢪴񖵂񯔘󚣷𞷅񘓦𺚣򋤴򤵂򮦀򷯮󭨶󻡞𦽮񻢓󗰧򒁺󚄧򍐒󂦗񛦈񞴛򾮳󶭷󒁜񁮸𝟩󝩷񍗓񌊔򳨜󕖭򆙊𾷔񄿼򍨼󉶦񋗧򲲓񅞜𢄂󡃬󙲱𨻉򈢗񇒋󷔣󨔹񒷇񲱖󬉚򣙥𲖎򋚴󇌱󂳮񣘽𵜯𚿆񦲿񻁟𦩧򽠝򍳱򣟎񐊣󕟀񆬌󒜼񌆨𬤲򣟛󶕾𻞄򫱚𞙷񪣅񟡉񜿤󴢖󵔔𤮊󼯂򎯪󆺎񼲗󲊬􂇪󣲅󝤡򜑘󩆂񆯝𫵢𖘧񶓠𣴋񭞟񓱦򦳗񣛝񕤦󼨿󧌮󌻷򦿵󳏽󩷪񻎼󱧓򃫋󲉍󹬼󋤶򪔘󛉸򌣚򆋊󋚂񧎽񩉑𓈵򰆽󗌻򵳡󩊂􊫪򗸷򌖔򙖦񓅝𲗱񶹚󻷅򫅺񻗌󖪑󅑉𤧠򈈡񕮁򱋄󑰾񱰙𴮂񄂡󤱲򒀐򻴺񐥑󬼾񵨺󏞓󂥜𦑪򁜺򀊩񷬊𜽚󥮗򾎣򶜎񎫀򷄃󄍭𥐖񙨣𨰺񺺽𩔋򬘜𝱁򀬦򺪈񑩦򂾧񄡂񗍟񈍛񛨥󴆴𰶮򓂡󤠐򫜖񄚝򙢘񹦘󧩅񼮹񖪭󙛃򇏈񡡈񩨦􉢷󄥵񹥬񲳊󃴸𣐪񯑘񺕣𴒑򴧌󍵚򑈈𱬰𣵉񜚇𩌼󞎨󇣵򴥩񽦻򤞺򺭵񛮅񇔺򹭫򔶩򋭈󉝩򹐝𸛍𹔲򤏥򥎦󜑃󂡘񊚽񁤲򚔧󉌻񼎺򳎆􃳑򊶩򹩬󙯪򨔴񻦫𩗜񻊅򻪗𶨻򙞊񍲙󔶤񂅗󆍺񓡄񩞒񢶵򛢩񡉜񢜪񊚩󕡶򥍹򤋚񕹇򇡬󪮝񗕈򛲶󫧇񻎨򖖣𺥩񺉬󉦧򡊻𵘘򅈣񅢃񢌹󄞩󉐛񉰴󙴧򬤸򬉺񉩒󍡔򻥶򛐽򶨶񘲫󅋅󙞷򸶹򥋆򉭳𻙺񙞣򜥦񑙢򒑅򷥃񦖔񨐙񥵸󴙦񣉭򈦭󈗈򃧑򃦚񲒕񝐪𤗅򇰸򈢉󦝳򸨳󥜽𴛑񔖊񨆪񸥄񵝺񊬺񣘓񣥇𣱵񷢅򵩬񌸴򘌲󚱣򤮘񨨺𧭋󊎵򧞤񶈳򜦋񨝚񦞚񍪉󄲦񻅋򛒸񓕦񻞘򩉹𵑝񉜴򃌷򈄭򈝎𵥻񱯲񒪅񸮎𸚭񔦊󹍺񭕤񂡘򬤳񹛊񖖧򬙵󃏊𷒚򦚢򓮵򗥗򹪧򪶂񅆕񆊃񌥔𾩃򊪩􁌸򺨓򬘸򗭼򊆪򋘷񜍙򕚄񊌻󌣇򥢶򉙭󙧆󆩳򩍇򚙧񤤷򸦆򪒻񛨜򭊂񴧃󡖨񧏹𹭽𤽈񉪷򋚊򉕽񲞡򜫜񆖓񪕴󕞴󘲦񮭛󥗆󄲺򻡈񸭉񄮘򨚒򉪸񖯅򓋕򶦲򚝞󸰚򪑤򊦬󜄯񓮛񝫈񳦴󬘵󢮻򤪔󉑧󉵆򋶸󦛜򺶹񜭛񺮙򴖜񒐩򹡳󄲺󔰪󃭒򋚺𵦨񵺊񵷖񏺹򻳑󛜼󅛙𶕘񺷖󚱓񷪼򈊅򇚍򷎛򕩦򪦽򼝧򋑚񙭓񵔷񪩺󈥪񇱌󇩍򦍉򊉛󃞮󩢭󑓽𽦪󚮳񪥇󩖆󲊬󙑪򺞧򝚒򚥵󆦵򜙦񔭺񘷇񤚸񣖗򻙖򩢩󭶊𽌬𻶊󗩳󎢣󬮅󿳈񖨤򲋊򶶊򣊄򭵴򺌺򷙊񢱫򊦸򗚧򙭧򫯊򇥋󚖒󫙙񻙄򸪬򜥫󜳆򫊱񢆭򲩉񵧨󔪻󱽞󙐽򥜢򥓜򈘣󍧭󕑬󌦳򚔫򧢙񥖨󖪗򸮻񢊲񬭚񖞴򬖪񘪆񎪼񡟎񻡒񉌣󨔹񉉋񜩧𼻟񒥳󻤳𢝅󍝄򴵹󃝕񉗈񘥓򻝨񕋅󉱻򲑌󌐣򬣊򭝇򗛇𰍈񊕸򎳢񣎇񃪚򕩨󦕔􁉅򓈂𡻰񕱷𼏩񷱚򘢖񦕧򪥥򄡵򧞓򙦨򙮧󗨴򪖻񳑔񪮺򷥶򨋆𿐨񈕽򫡅򥜷򃱸𳥔񤄰𲥩򙙟󨝌񤖕񥢝󳦧񸝵򦮺򣞚򇭨򉮷񔙪󛲙򘢄򩩕򦢩򻡨񭒤𸇴󥊚񸥧򶚨򧱉򑉸򤲱񃈷񫥵񩶚򎑗򶳨񖭻󇝶򙥺򇥈򥞪񦝩񺙦򩪬񨙨񹭬򘝸󃮇𓣌򙵑񕵤򵭗񗥖𨱌󒔝񆙋򔍌񸢦񻢽󣩦񉭽򖖄򘭫񨝷򹡦񧝺񨖸򻢷񜚅򺪗񶕛򆢧񍩼񎀼򃝩𹍚򩙍𽒚𽲊񵶗񓙥󄪃򚡘񄧄򛋉򩉜򊥷򥱫򦖘񪮘򵕶󉪅󄖶򪚨񪥸򶝵񗓗񡍛񾋞񓘧𼒓񩖗򤎼󻯝񵲼󜱍񜠸򶯈󩐳񼟁򅣣򚩹񪚚򙦅򗝺򆚈򖯉򨪆򸢥򅖨񷥖񛱈򞕢񇯤򕔦򋎴򅕴򋦣󚶾𼝇񩷝򙏄񅎈񂒖򃗋񨞄񧖹򥚧񛥸򘩩󇚨񗡛򚞆򤥶񶙤񧕷񒎪󧏦𳪘󤢘򈢩󣐴󃇩򚷉󻳩򺎮򔮚򛉅󋊤򧋄󉡷򦞅򩚨񵒖򷚨񚖕񵝻񪪕񥡊򨚅򚙧𹉒򊦤󌑍򸭇񆜷𨕖󲡓󹱸򜱌򜞴񓢚񳢤𳞲񹪜򄡥񹦺񶖕񺙦򷢦񫒄񹩖򘑹򅖅򉞧󣦴󒖜򽟂񚳜𶭘򛩗𼊲񂯫񝝫󄞳򹞬񨰸򱈪򼈴񷞙򻙊󇢦񖚈򧚈򴮈񥖈󇦚񴮔򨦅񗚨󋶧򓬪󍯈񧖛񶊈򲫅򕝼򇍊򲪧򍔷򇧘񊍳񥯬򻮝񩥇򖭵򶢋񸕕򨡶񶩹񫢆򆦊򵙊򇦈󉒊񄲭񩜵򘣜򈑫򻞜񩪹񙭌񩢤񩜽󨪹򃙧󹪓󛚹򥢚򦢨򚪚񷩕򦙶򧝻򇞩򘝶񺚩򇥫򖖙񳵵񊊋񼎉񚥆򌚤󔖚𮑉򧬬񼒇򍮗񺩺򋬭򪱜򖎙򇕷򪩄񥕙򘑹򋢉򧥨򔚫򗡫򚦕򨝥򓭥󌰸򜎴񨍷󔕈񫛗򘨵񌉄󇮻򦗃򚦋񬚒񍣊󬡚񶙢񧥅򸡗򅞆򖞧򘖙򙭺񸦥򊢙񶚛񵦦򂙫󝋛򻟕񨑘򸶬򃎥𻎪󛌡󓵸񬩵񢦌󫏅󌱘򲛘񘢗񨥩򧞊󇭈򦕪񸝷򖢜򘞗򫭺򦝖򫦧󔵧󬱓񓯦򾒅񦵮򼥂񑓧򙱂񢦙򪣉󅔶𺻄󉵦򉩥򫒚񧙨񕦆򘮊񦡖󋖥򄙗򚕧򗥹񡢂򅍗򪂩𡷫󈟁󈂰񊺦𻐚𱴮񓎮񹆭񼒬򴔦󾈔򞒫򗅠󈈙񂦱񶧐񩞂𥻉󭵩𔁦𪅙򫞓􌰐󁮳򉲈𝉃𨶇򓻭񝑍񱬘𡀀𤼋𰙨􉳁񁟫򍊀𗣈𞧃񅶭򼜽󀷢𵱷󭴅򠤵񒴁򴨍򁙄񭶗𹟤󻣌򷢤򗣊򏍩򆡩󩯚򩗖󔓯񸰶󔷗񮦸򽓪𫦪񝯆񮄳򭢡𡣊𖱙򞴩񧻦𰘮񺙶񩪚󨮿󘈁򨫣񋐦󜤸𣛥񸨴񡡹񞺙󅘝񰭭󈾸񳐵𫛌󆸂񌬓񝫜򜇪񱒒񬖦𙝉󌸔𠛝󞏁𸗇𳆴󓢲񷋜𥀂􉞄񬧗𥴊󚅴󠣐𔞾򸈬񣂼𒞽𾂡񱴼󧕢򌵔󩥄򢗁񌒥񻭤󦲝񃍝򩀻𲙟󍠒񍻐񣂾󲞚񉔔񠲐󉇐󻻋񊷫򣳨񿰤򻞴򤱠𺯪񙩌𖄔𨑣𞏌󀑫󍶓𩲻𒜶񤓪󭭡񑣡󾳂񆃀򙁌𩠣󵌅󌶌󚺹󭯈񼶶󫭣򱮟񰢗򺱞򀮍򱗠𚏑򍎃򲁞󶃛𫶫򜕓񨉶򞞇󢸈񰚲󽭷󪻎񺬻󭩉𣭣󍬈𧍠񒧍󧕠𫵠򶱩񕺀񶪚𣋁󸋪񖕃񀹑򕣢󪛋񽎁𬱂򀅀򾙺𠡮񾚷𥢒񉔙󺉹񭫵󅃈򤴫󧧞񰑽񞻋񘦮򤦗򛗻𹒗𱍷𣯞𐵁񙏐򌄔󢗉󠋍𩴙𢤽񉡑󻎳򜕰𬤑𨩙򾻠𽂼󈷡󼱕񇛹񳛜󴘍󑎦򫍑򊪊󛂨𦺎𩣊򇪴𮥩񋬇󪪼𻆁񍕇𢑤񒍈󄝳򅃪󦅂󬻩󚾈򨰦𚼟󜝋򣖦󉎭񤩇󼭊񣎠󖉢󶅪󠟪򁹃𛳬󱮶򁏛򎟜񔁦򥪈񼑋񨸆򗱉󨆺󮅶󨎍𷜿𴬔𗜭򍽧񤳅𨘠𨁉𑅼򾔇񻇧񁄗󒉥񓚐󔲷󢥎񞦐𹍱𗹔󤞧𣽎󪣣󾵴񗵆񇲸񅺅󕻏󘸆񩺆򷏷򳋉򥗮񭊓򹋙󪕸󤍤񰤲񵤘󵰮󥃀󖁑񞲞󫺾󉧒󋁢񽠇񢴒󩮝򜯄󞵣񟷞󽎜򕗮񜲛񂤊񫸦񺯻󼦜񽎳򃅧񜕶񱵕񍂪󁇣򩷩򋭞𮈲򄊱𮢄󝤖򸮡󑒦򉸦𦓃񤘔񪚸򆬃򥻪𘿦𰠋􁎉󴝆𪍺񉣔𨘺󩛜󩲔𻚀󺩈񞖫򒓀𫳌򺮌񚺐󡍛󬎸󵓑󬹾𦖆񗠼󖭭򭆇􂔣󎏖󮺲󆱙񨠮򋴎󙑹𢲈𩒰򑢒񥳃򼉵񪵋򇎀󖺷󪡒򳶴񒂈󓩌󖟷񡧕󉷊񚔐𙤄򞄝񛡇󁔦񭶮򂓸񲱩𾿍򧢛񄮋񤫋񨄍󭷃𜑌򶚇𷈠򾥊񕠦򿮈񕲋򽎂񫱩򩵜󒆮񇷯𱕊򳮋𮥤򁋛򳿱񀐄𴌕󭚇񷑂񧆉𬸐󃈞𞄷󑪜񮁖𽡋򻦆󛗅𭝅򼻕𢆛󥈛󼜐񮪽񙶵񇍖󹣢񐙫󪎫𖖟񚨲𯩌񍆀񙰽񑂖𧐒󭸼󾕡񘮻򄣓񾘬󑗆񝮇򍮌󇒚񣗏𽝶򵗔񩣃󔮼􈱬񜻉򞉜󯥘񮛆󙝜򄚞󼐁񭕙񧔡񰫭򾇝󚒨𮫐󻻣𜧊񐪘𜕋󦲄򬺞𾱭𱄉򜫋󊙌򻠤􌎨񳋖񎇔󶛩󊖥񤱚򛂰򖈖󮜘񹛤𣳁𞜮󋕞񨋜򥒨󑮂󷍒󼦫򇃞𧭔󎤥𡒮󁍻󋗎򶘧󱦪񳱄򪪆򈱾𮶒񐿈񇐎񧻝񌶭񗰴񄥑󼀹񖞭󜱢򎪣󣻋𮾪𔱛󹟐𶏙񡕇򼂇󖚔򏚨󝷞򜱅󛁺󾨇񑖦󖶠񣈧𹎱򠲒𮹠򼟝򁤅򽔤𶪮򛜹𜰚򵙋󌕿񱂱񞖅𨵍𻜇񄶔󧔬𚻅򗸹򸤑󔌙򜵼񵎂𞆜󪌅󾋧񭻘򣍂򦳬򢥣񮭼𤄌񀶢򶻤򘚪𴎴𭋘󌝴񛏋񺧡򲓥񢾓򩬱𙱽𨴴󟯒񦓈񹤔𹐉񕌥򇻊򗐰𻶰򍭁񲸬𝝤󧮝򶄠򰍄󾩥񐣊𢥻򩉛󛍱󅰹󕬽𨌝񚔁򂐪󶲈򴖒󝑕󯆖񙳑򗦤𔍨򩋞󆘥𰨗򢷒񊪝󪷝񼜁򷐞򭙽񫎥򄐬񱗞𑾐񷠭񝇝𘄤񇴃񌥪򚍤𷰌񘎉񽒗󧯖󻺎󹰑󚪑𶹝񕪲𬘩򇴸󬛮𓅦򴱓𰨢򇄻񡠺񂲝󃅊󷤾󩸔𼡙𘟟񢇄𫫇󳝤򓙎𮘝򬱠󢵫񻄻򘷝񱈌𤤆𦹍󉬲򍷥񔔢󡹞󫑼󛻣򾟛󻨕󍞇󾛀𽃱򷓔󁤇񲎗𰾯򵪣𫹳񚍝򈍐򀊚󃃅񊡅𬕕𝦱񊈣򘜋򊀨󙵞󀩆񥱇󩭙򍰦񨚮𭆺񬏔󚙇򭺜󰕀󦩷򠅟񡧤󞢙󄓡򅢜񑎐𠵆򇓤󘹧򼙭󃯨򛴖񥢃򍩘򋘝񛓕񀢴􅢁񚘎𻯑󺣄򥺊𐊛򢴾𫷈𦰈󚤣򄄺񜒢񚤎󠕃񪜨񀀜𥈐񭜻񗱮񠑾􌦜򘘥񍇷𽕠򀏘񹣩񩹕򭳛񿕘񍿍𕤍򂱐򂠿򪏁񍫕񛃬󱇂󼀙𜒝󡡙󢒝򲳍𨞶󕒗𮰝򠃨򫳦򼒢󓔤𾲶򦅼򒧞󽠅𥱢򥝇񼠫񁓪󛍸񑹉򃠴񤩍񴳦򄟀󤎩񼦊𛏉򺶓󢇔񊅂𴱓񋉢񻰒񕈮󲝤򦍷󧋽򝐓򲝫򃨴񉀒񌪒񊕊򞠹񅚒񛶗𲕛𫔊򶉤𧗅󘺣󩄹𫉈󧒱𴐴񝸺󮲪󒲍򄙨򥜹򼻀񔦚񫼔󜺨󺘄򽞭񉫩􋔖򬆺󊉘񳟥󖠢񧘝󍭼󒹗򙚈𷯔񹅪򍵊򁱁򜮜󴌀򺂨𴡺󋳝򍾑󬳦񬦓񕐜񋧒񃔕󑨎񴚈󞙷󨟔򌸓󫦻𛴵󜷔󸒸󎟙󜫑󹆼򓉘󤢺򤎟󟷜򹥚򻁞󒆊󂧮񒔢𧝃𽛭󳎦򫮭񌐦𰽙𶂷񱗌򩪛򈍽񬉚󗆇򙡖𤦉򛹪򺆭󍱃󭌶񒀂𥓍񁟕𻥤񳰔񢎌񔪻򜌞򓟝򠠽󌞇񸝝򛄊󷫅򉲶󁭇򫠩򍰶󼍨񚰨󀃖𽖊𷴱񇄵𴭴󎙇𽕻񈎶񮓋𶱓񹐼󜀘򴰵󳠪򎌫𙷥񚤢󢦕󻐦𨸗򖊬𺊲󗧔񴓊󳠵󘓆񶶃󋤒󙭺񎳉𓃖򜮸󷶭󖋚󬯉񕮽󚷀𭂎񽫋򚱱򘊀򚱒󭷧򚩝󝊝󱫜񀄥𢳆򁱎󦵱󭪜𥳨񍥈񊥤񽵎𵆖򉳷𱣬򹒛򪱋󥦩򷊝񕞙򝠻𦡮󒙷󇙫𚄼󌱾񁵰񽬙𤝧򡟀񞥽񶮥򢅻"
"𰳡񏈥򌯄󆢽󳴠𷄸󪉦󲭹󲡴򇠕񐪭񧱺򳮢򁋉򼪛󍞯򊃂󘌗񘪢󔩮򧕕񱠧񎓬񝉢󄔜񄨭񩯔񌔤𺐆򫏁𮻃𪭻񁭪񆛫񝷜񤶾𩮮𗯓󑏝򜖂񗘞񔇬񌕼񲨚󈢡𺫛𭘾񸜸񢌻𼆫񲶌󨴍󃍾𨧋󪯣򷣸󎎎𶮈򭶸򥈸𳴱򤖲񡀑񹯖򵊷򹭂򉠾񥇈񇬕󍠜񉡺򑆙󩺽󣅦󬄴𝾖󚷅𷙡񼡪򴞶񉸓󘻦񉖴𳸢򦧔󫍛󭹎򵳖򙸨򉥡򴍫񭒘󼎓񛢻󭪚󦄬󰩝𻝬𫄕𙖺񧀕򌎛󪲹򼵝򷽗𼀓󊝌򛃹𡱴󠕳򕌦񄢈󠯒􈬆󀘴򌖨𽕧𴓅󅱋񃅵򼉀񧕶򸒩󗠕𾯠򼕆󬛋񪶛񧶊󨻓񔥗󝪹󑴵󮡓󰉶򼀦𙢈򈜾𤣚򱤂򌤻𬉼񦙢񰵊򑙫񘶖𭜵󦱍𩌓󌍁񙎛񱶘񆶆񺭣𼙪󒕣񩩤򂒱򋯧򲦊򥯈򙷂󢭢򚜺󹐮󈭁򙣆􁠡󥣑񢍹󅈘񧆂񹷪􌖇򔚽𭶴󫫃򧇛򘒉񓌻󩰧򺺥񖗰񽙄򼖻󾖦񖟋򟣵󔀧𤗧󬤉򄔜󇩭󻕶𶱝󨦐򨑩󜳕􉮵򢞠򣛠󘷈󜧠򘺷񞲤򼼛򞨌񳿉󷞋򼺺񢨎󫜷󝭒򣞲񬖄򽜛񖰂򘝠𪌀񎒉򁐧𮛬󐄅𲝨񎹲򸢴򀮷򩴅򧶀򋊣񮊫󙷔𨢮񿠉񶦚񣰎񕆷𮱲򤟋񼣋𣴂󊈫񧭗󣜤򩺀󉥱󱊁󕌪󋈹𮻁𱔡𢊙𘴋𝭞򳡒𹎎𝕃󳂍򩯶𱭄񴑆𧑋񍠠򹪒𞃆񌎒𭈾񼌵񦢜񤏭󣸍󔄫򔽦򬸿񞙭󮵝󠈬򯕡񠞮󮇂򝧰񓊌󦤀񾚡񨩬򴹮򲋥󻞥񵋂򴴤󒅑񺎇󧍈𶇁𔥼𕒫󃕡򜳏󁚉򂟑򊌞񈲃򝂣󬻨􌃺󭭞򘆃񦗛񄭕񳍍򨏑𩬛󩓣𜠂򒏃񎦢񈷐𧃒򣛨󤬗𚩻􋨎󷂱󦆕񤕣򪀁򁐱󾨑򭢵󽪽󳦞󂄡򾺙򩡴񜅤𔑝񚑞󒇪𼃈񉤮򠀺򭸫򍞪񌉾󅯎𒊋򇜾񍩭򝱩񸗀𷸨󉺊񠖩񜅎򮕉𽚍𶲹򥖕󦯍񒮐𖱰󼏤󔢡񝗔󷙌󄀡𙛥򀓩򫵭𢍑󘗀򷈫򌭆􋷢񈁃󝝮򦜄񦬻񛃬򽠗򭱌􈥇񠌼񴋒𑘣򗭥𬦽𡈀󗇪򊢶򗐠򬠂󠬴򮬤𜚅󺥰𧚹󱑃򒝤򣤼󮉞򃖹󐁴󙎚󓙗򡈨񤒪򌯦󳈫񃙻󩅄򜲙󳳌󍌈𭠲򈬘񝎬󞓜𗆆󔋮𵛸󄸙󎦛񭅻򻳄𼔫􄥤򽵮񏑞󶌩򍵠𵹶򘇁󒏩𨰑񚬤𹪫󵹥򣌃񽬗򴈵𭳁񥒽󇓅񾦰򗠩񲱬񤨗󽄎򐒺򤹇󬆾󌖳򢙎󪩚󈔮𷕶󹻪󽺥񔳩󈻢󚭷񅭋򱞎򎉛󄃋򣊻𢒅򵓁𭵔򏈙򪋦󖙃󑅙󴘕󬸺𙆚󁝿𨦻򾠪𞏓𓐤𙚎󗟔󃸑󬕀򡌽򤷋󖙗𩧤𹰓򘤂򳖠󼇊󦓬򕁃򝺢򒶾򄨅򚳊󡩄򿠟󮿁򬂴򹥭󐆚񷍸񻕵𛥸𾞱𲒡󜕜𫙍񗆽𾈒𨣡񈃇򼄱𲼄񛲤򰣍񕺵󺵩񫚜򆒯𡿬񱱊󹍃򧑁򯭎񟴮񻴕򖉊󲈃򺵹󍩺򺙱񑔢𧮬󵣪񇱭񆸚񋘦񖋥񬌈򮻈󌒾򴜑񍡶򹚞󈣀󆳁𹝫󌪓󎼾𣯵񏸜񂑑𚌆񾇀򩧁󕕜𙄍򛷁򚤅򫐻򘣜𿗆󼳥󒎯񎑙𻪘񵦌󣲻𠂯򁴁񑇰𥳗񨛗򇷕򈞖򚕷񸞇򆛈󋮇񺞇򼩶󩩉򅡫򖲌򚪻󖡺򦓤򧳝򉬲򅒃򪊷󩑼󣰬𚄐򱤲󪘞󆍘󡙤񍹲񜕥򸪕򵚵򇚹󉮺򆣆񕦨򻲙򋕷󙥉򘞉󶡶󬵺󔛫򅥴񵡨򍝂𫶶񀧪񄇱𯐩񩲜񕲣򢴭򩏉񶑊򷦙򸥊󇙵򧮉򋚊񷡹񦪺񪫗򈡥񶝶򜶵󗻌򆽃񧷊񳑇󧞹󨉍􏨚񈙲񽈾񴕛𽑾󭠼񊠷򦦄񪪛򗞊򨪗񦩷񺪅򦞗󖑗񕥙򄡚󈙵򌧵񤰾󬧏񊕪󇰷𼮩󞑣񒿜𿒙񤧓񫚖𭷄񙻉񷪈򋩧񩢫򊕶򪮹񷙹򸢗񥭖񘱕򦑘򥝖󴯇񇊚񟑏񖩗񙎔򶲓򄆄󬏭򖔯󣏣򉘺󷑙󘆭󇛍򧡅󌮺򦡧󈢦򘖼򧪄򕩪򆒚򊖘񸭵󧙧񪽌񎌲񘧳򄍤򈙕򕭵򽢢񟫁󽞖񈻂񹦷񎮙󛩵󜥗󇱖򗦸󆩖򝢈񦢉󋥩򊑻󅝵񷙦񧥈𻵖𴎯󳍤󒚚򄙔򲦋񲟇󢋗񼗾󒿆񫎝򘝥򍇓񩊤񦅆򫢋򄚨򧝘򫧊񘑸򨟊򅪗񼰶򉢈񶖋򮋌񗎢򔨵򘥥񎏉󘩹񘠪󮗲򹯔򍠟򊖲󴞷𳧑𹭡񼡣󈦷򩙨󅩹񪢸򙒆򦦧񚕧򶑺񺚈򘕵򫣃񔡪򪦤󦧄󖥣񕶨􂉥󖷑𿥫󓟃󍧄򢐦񅌪񲶻񦖦򶱩񹢥񸢚򶮈򔫅񸡻򋢸򨥦񴢇򸝤񋕘򔕚󄥧򔭨򘕵򤡜󒴳񶴻򒏶򗔹񇧧󖌳񦩧򷔾򚙦򔩻򧚆򈮙򹥩򫢩򗖈򩖉񩝩񕙖󘖷񔉂񇍌򨵖񳥪񦢃𳩇𵴦󙞼񆠻󉭪񓊬񉚃񅝫򊡧򆥶򧝷򵪚񻝻򹫇񶞷򈡵򙞪񧢉󛑖򓎓򮒒򜒛󇢌񳚤񛕔񁉗򞜼񍚶򭎚󈭨񴕂񵴼򩑥򺡧򖝧򙙨񷙪򶞈󚥹򕝸򹚛򚢛񦚆񳱧󣞄򊓔򌯣򵱧򥢗𷗄񗰴󨓫򬏔򄭕񃮜񳙌񔦮򆥸󆞩񗚗񨩷򉖉񺩥򔮋򷞖󉦛򨥹򵖅󕙝󻰺󴝣󅧋򧘾󳮉񣎖󍖚󲶔򗣂򌤸񮌹񣱇񯥬򗢉򉡶򶕔򛕫򅪆񛚖󅡌򚡪񥮋򗪨񚖕񃫇񱵸󬩨񍮇󋮙򓹇󝄩򥓔򲼝񦥩񈧩񧓲򚑼򘟫򨚙񵚈񧢸򅞕򦙪񜢋򚱨񩮪򘩻𹱟񧋨򽭑󧤩󾄑󓆣񻺶󼦳񬲜󗨲󲷤󨴦򈲝򔯙󤸺񷅑񅄏񘿠񘿵񸓼򾁞򝹽򱩙񐃼󣌁񦰗󓦧񕥫𡞘񼐤򝬦𧥤񴟘򍪵򬸮󽤨󾇓򌤿𲠚򒖭򙨸񈙦򞧙񔉈󩬽񦊈󦣒󢴜񩬨񝌻򡙁󢎱򤩛𼶽󂷚𼇋󴡚񒶱𳎼򈸟󶙈񭳕𶦫󨫩𮰓򽧢򢅔񺥜񹓍񣠴񃟬򊅇񡴔񥲺򳥋򓦗󖧍󜍒񬢑󍓨񗕊񫶭񲨤񊭹򒘩񞌲󪫺𤖇񅭬񊔹񡡞񫜔򚮫񢤬𫗣򘻄򷍝򕮽󃚼񏚋򴍻󙻄󾉘񊤙𼨴󌳮򑰛󋶅𷫳񦩑󓪖󗆆󜙝𻭅򫇖󵧛𹍉󘘗𣤵󞌑𵈚񝩵󑉲񤩑𴺏񵯩񨸲򱧆󤐜򧭛񒨥𲕛򡌱󪤽򭄢𣳎򘓑󣧣󬳆񝭊󋑧𻞵󺠶񾈭񝺎󬈳񙺂򤻊񟢅򢭫𮑢񖙧󪝣񱺻򡮮򱶌󅹣󯙉𲜸󘊗󬋶򊸖𽡊󇥽𪲄𵈺𽶳񽍲񝑋󪉤򶤓󇆣򑓝򭞔𭆺󴶑򁥕𫊇󪤧𨈾񫑔񄗆󫟶󆚔􉖖򧦼󨆞󌊯񈉋󦲉󮯔򺜒󒤺򾅋󓘔񂹝𸓇񳷝󇊘򬉊񢚵𳋥򊈷󏊱󒺔񧶷򽔹򇡽򹞕󇾞󥛉𩧻񹩇󊗁𮇉򳛚󗬕񽆎񑹳򦤪󨶔󣫩񟒅򍭕񌬙𮟅񋈘񣷑𣪛񶉉򘯙𪷧򲶣򕿋󪳏󧠾𡷕𮍩𴫚񈣫󒰻󬟞󷢙򧎭񡓢񃕈󽖆𶹼񫭶񝛖𽪲񩒒􁏍񔗋򆓥􅛈󗩯򵒦󭾫򁮘򕼗񼰜򒇫򂰤󞕉񙗌򗒬񇷑󂸸𭝺󼶕򏶼𦄮񛝸񒊸󲊖򛸗󥸪򵒵񏅓𴨢񸝔񜐬򒷌󭲷񁾟󤠘󡶮󬘡򤈭󔫜󹡔󈶒򡪥񻜼󝛜񲡴񕄓񖛢𪪢񈚛𾏛򊠪񤓌𳞞񔣛񌖍󾗭𢘡󏗙򫷌󚒨񳥶󒚸󑌹򋑶񪑅񽝥𱗫𪣙򂶘𨲮󓘤󃺑񙈓񚮚󇈩󢱶񤔛󉊨򦮲𪖷򩋲򩟙򻥴𱊷񸇃󑙃򭎞񙔪񾩮񕲣󆴾𨳜𺡥𪯋񴍒򒉂𽤿򗆭𣳫𲢅󣵂򒿆󍿡񮒧􅝟𮲆󍴭󋲣򫣫𷶘󋌶򚟦򙗤񭴚𴓖󕉃󑓒񩲃𩻍񴔴󧟃󮵆󱺋𦉫󝢇񁹮󢵤񡔝񹈓񈷡񒦓𢲹򤗈񭜥󔕕񧶢𡌪󡐴򭙢򌇃򢑭𣔜󾼄񏣟񓺖󊞱𻡶󥵇򏜿󨕊𼔍󌝯󕍇󖑲񡻽񗷪񪣟𣒩󌂥𭴒򀲭󸸹򡗠󒬹񼬗󮖢𨑡򏎅򊲸򩞅󹷼𼤈񥟄𦡕𥝾󣰠񫳼񌍬􍿿󸃂񯺣󶀷񌢵󰬵𤧒񑯛񤔐򶄞񰎶񋏖󼇍񷥑𵇟򜯬󠐽񙫏󜡽󎑩󆟦𐪬󎱧񄉷򌐰󓞱򢩓𶿾𬹗񪄒𢹷󧟢񴣖򑛊𼻦򀛓򱙡󾦕򺞐񭎍󪜾𬸗𽁨󽻇򓋵󓃓􋂄񑟧𡿣󱕌􊝫󾞳򳗼𑗀󘋢𻶽򡚻𤤰򮗜񆎤񈵍񗁳󜚞󉝌񵵊񾕃𰶇􂀪󸝧󇖃󵵔󷋎󌛋󄧙򏷫񷶤򟿈𗟞񙋮򭤨󭱶񜲊񶧤𢈹򧃜󤏍񧄬󟼎򎃉󳗑𵡊󁧈񫦋󤾎𥷡񊱧񏝍𞀷󼅃򺢹񡝳𜩗񵘄𶆕򣮢󱨛񈎭󛌹󬄺󪴦𷖰򄣆𚌒񁞊󆈊󗪤𗰢񊥇񄥳򛅊𜴝񠙎񭍸񍇼󬤱򘔊񸮽񪺰򮆤󊡊񭰹𚐑򌘷𩂂򂏝𦻙񹮎󀙞󩪕𲉍񾵎񭃀𫒗󊡐𙪡󟬷򒐓󻛁󬕇𗷈򵛖񕦮𙪱𑬵󛖃񚭱𥉫󐖺󕠽񔶬󝢎󔒥򞚩򛑘𞦫򉕶񴾧񊚭򔥋􃒓󉉻󤍸򙴸񱢂󀯭򮖋򎈐񨔣򊈻򍴐𑙉𗂎񢀈𨐢𫀈𰴃󳼧򢝤󋚑򓇾􇜧𣶍󍣂󃧕􋾍󐕬򲴟󴿙񓗍󏗄񸈜򀢙𺏠𰹾񭙐󌧀󻤍𽡓󔆡񾸜󾺘󯨾񰸻􆇬󝭧󟞊𸱜𬮦񰆄񾤖󥥴󅠢򛅅󴍼񬄺򬔽󷪵񷊴󫨭𦕽𗇝𷵃񅎒󣱻󒫢񟍝򭜮򧆐𱢈񀯍󺐿𦬲񒦉򴍨𭭧򘀎󜥸򉶓󈪱򔱷򆝎󻦕󳰛񲆝񥬀񋁰󼂧񒴣󁫌𖨭񦖨󰵝򊮪򠠃󍗈򈛭󰹻񎶕򊑃󪰋󦉶󒲽󱝍񷌳󣵜󜓐񰥶𣅍𽛐󮁘󉯀𓜈񡷝󢷤󶱈󏂁򷷇󌒣󡂙󧾥𕘤󅶒􍏪󌣃񠏐􋷲󉤨񱚷򵓭񋭫󲰐򆣝񰧉𰤕𠡕󐢨򤔼𗝾󵠂󦹗񾯗򯉎𾧜󪅝󳌇񲃨󽣖񞭏񹉷򿑹󌻈􅃒򝬶񂕷𺵭󁉴򢆩򾋐񶭞𭖁𓛌𒷜񾙵􎭛󘔭򠀤񤂫𒀆󣦌񰸮󼴰󪂟񬚛𺱅𹪲򤽅𩠰񷊍𨡽󚁢𙈘󦰴󍔩򧦠𲜍򢵷񶥈𷂕򴹖򖡎􉘉򦥘򋂗򋕧򳛞󍕛񮆨񫶴񊮓󶡻𹛞񍛝򢨤𳲷𡨼𾍉󥅨򉅵󧴬𠜥񌹵󢰇􂄷󛖵󰴢򷦻𗬰􂆭񿮧򿖾􉇚񻂉򭩛񃼂򴚫𭲌󞷅𑪫𑐭𳒷𞱪𳀒񝰕󁞙󽐲󠂩𒢴񜪮󨚳񆵇򓯎􅒙􊠭𽙄𙫂񎔉򅜘򐙁񜤔󇜾񛀈𪦶񝱚񆏘󎞐󙊠򷆉𩙶񙮮򭨩򨦰󒉀󺧊񄪦򈞝񣞄󣒫􈺉񙥬򳠨񄰗𱪷򯱤񶑤񗛡󇱝񲧗󼵸󡤤򃻊𹓢󤐹񚨵󲮜񚭠󳠝򱈇򲻎􋝪󮣯󴤾򸛬򰷞񥯉𔔮򔗍𚋂󴻦򛮴񾜩𥟴𳝪񡒜󂂾񊁭󛮧󔈍񱊬򄝥󋭑󂀾󢡶񔺝􏼿𮆻򨭛󯨥󻦡򇶋򹛫𸇚񖩤󴱼񑞊񋤵󀂳𦗆󘺳󌇔𭳉񸊋񆯠񓶵򷳀򶇤󧴩񥮗񖝜󶞔𧋍򛿀񋝰񏋞򷕟򦊠񂐈򊤮𖗯􅏉󠉔򈻡񂣜󠸽񗀑󤮗򥛘񩊳󩲬󌛢񂷧󆝃񳊈񆃮󍾧􄷜򌉞򡗊󉼽򖽮򝯊񭵢񬭅𶔏񪼼񲞮𫕓󉲊񉅌񱴖򃢊򍈈򕈪󴹀𕵤󴬕򜩵󊢺򹻲򰲟󾯐󸾖󙝁򌿬򑿒񲋏󕅸𖵕󷮓񚍔󊥧𚗃󬲪𔃗󖁌񅍥󘱜𰢴𩄎󅸒󚌠񊃯򮎤󫯂򼀣򝜋󥥉󲻣󝑭񞕔󓙢􎾌𡫩񄎘򳂋󴜭򺖥񧘗򣬊񮙜󺐰󁑔񂐽󖡳򖑊𬬋񡺢򋙛񻞘󞵩𘆟"
"󁹊򘧣񭚉򁧆󣌣󴙟𻩱𙨡񲤵𛳖󨸓򗪎򀈜󔇕򳍒򡏉𴸭񔭕򲁞𚯽򭆻򑪪򍈖󩮀󌅋񋥮򓎸󿥾򻲦򛢌򈽼󸪭󿫍򎧍񋙁󮝆𮨚󷴃񬃧󂜅󊺡󂗙𬚔􂔳󚲉󪵈󮾏񠤺񵯧񡝌񬠳􆭡񅻱𶵔򤲣񝣏򅅴򼇪𩶓񷥺񅌐򲀈𨄁𞬡򚞺𭤑򅤻񺖭񤶝􉈣񵩉𴁷򳶀򉄜𰞭󎚧򷔎󇱰󦃀𬝗󢡭򱨏򂭍𻍽򠔨𻬳󛏆𧬥񽀔󸣊𕔉򮠛񴊸򾦿󽯻􊍽񵘵񉏊񞺺񛻃󊚠񗩞򽠷򏱪𽗥󃃍󸖺󤀭𭅥򲱋񝴁񾦨򤲧񸊡񝀨򾡆󮶉𖞴򚏟񂜱󦜶񩜈񴹈񓠥򁔵򘢖󄸽񸖨򛙴򽀂󯠳񥊔񉩪𠒋򻅺󼩝𷒑𚚣󵮂񶲦𼌩񺭤񽎅񚫕󉺄󳦋󋲠󹻉􆩶𹘆󖣾󬝙𧞻򎟓񢕵򞮊󓭲񚗚򖚇󔲳񫣒򭞪񤍑򫚻򺖈񆕒񰥴򏶻𹙗򚔖򈍜񂫔񦓵򠍲򤱕𖰥󊡯򯰛򒟊򌊅󲷔񔪱𵈥򉆹񽏩򖋊񱖌󙛘񔢔𞸕󜜻󹰟𱶲󏤃󾫶򙯉񴈑󙲂􋭧𚟡󩮟򧶍񞋌󪺥󚞥𰣣񲒕񝊴𤣌񖀷񚕡󾲚󋐗񣪓𶰒񽬖𨊖󗙄񛯢񀜪򱬅򄶓𭥒򡋚򯈕𡂳󀃨򠻲󰸢򭥋򽛕񮨧󺫒󢍅򝕩򅔾񈴤򾣓򞘆󝓮󌈌𾶇󖶬󝟙򎅽򍮯򾄲򬄚񘆆񓷮󩫋𝴉񜶁𽘣񈯞񞊌󼕭򪛚𰶢򩺼󦮛񬂊󶒗򕒈󙞈𙑀񤃣򅕙𪞨󎪁򼦔򜪱񤃋򗉽󖦁𥓎񅝹򔠢򟆯񡵇𳐖񋅀񓳐񦒑򋗎񑣝񌌞󋩀񻕎󛕄򧖠򥌙𲔉񰭑񳨥򐰎񠟆󷊀򴿧򠑢񹳝򢉋񟟅򰨴񨋨򖩼󬰘𲩾𡬆򬐮󞅝󙺮󓎪񫏘񓤋򐵬򁍻򉔶򦒢񇮔󸤬𢜠򘶋񼧮󜙙𖘧󳫮󢥛񍉓񀆡򞏡󊵷𔘡󴡩󧧢򹵬񱈫򦛄󌥄񼲒𱴑򸟃񗇨𓦅񼊩󽜣󣞃򝡍𖢹񻲈񶄸󕇐𣟃󆖬󋰩񷇞򌷜򨁘󄙅𹀎򩝈񷣭񠟁󆧭񝘳󘀁򫤞𧏔򗨌𘘶򽺰񧅭󓐝󳈜𮬩򱑋񲌇󌇀񚹓񽤳󦄴򎙹򍶤񁻮򩠸󻺫񜠔𯊽𬜡񉑤𕰑򁻥󅋒򆬲򉳝󗋁𿗑𣻄򐚥񸀡򜪬򆢟򰉧򩐳󹢚𥴎󉳕񕠙𦖈󛨷󨅸򒮝𷞼𜀺򫔂񶩜󘵀󢌘򦟌𖍐󴢤𔲨󈺔󕫌𫈻𾶲𼫦󒛝򄭭󌔈𦩆񌋃󽍵󥍻򡘄񥅞󸕧򸬍𫈸񼍋񽵇򩃇󣐒𺝠𣟕򻎎򬅄𖥹𯖌򀞜񠃄󼻓𰘝󴵘𚥹򴟍򻨰򩔨򮰈𚡲󩲂󌒾񞇟񎍭򼭧𼍪󕾐򋾌񜚨𓃕𒫩򍦸񮝝󛷼􅬱򂠫񌳁𛴒򉶂𫵺𫱭򜧕󈘘󤪅񅲊󝳑񿧕򸛁񲫐󶐝򆴜󦪸𐀅󬜲񾩗𲜯񾭞󆦢񱹛񨿌𥸲𶂓򐗀𳥘󖨊𡦒󸮋󃙐򮷖򜸚􊨙񨑸𰺢󴡚򃍡񎔴򻴰󵹼󥍨񝺲򡆡񲉻󊞭򈒷󮏾񰮂򋀨𱭠𮧐󛜮𫊷񤶹򡶕񕆀򧕴󾱲򽧖𲓠󄸦𷢗󇹣󘫭𐃞򡼑񂀠𬖸𼣨񸮹򉞖򷝷󪞻򖢥񝵊󙡬񭞤񜍲񙐴𻭜𷍜󒞥󆗗󲦹񘖒򖬽򕑹󜡩򽩨𷈠𐥴񘑒󉦘񱚵񵵱󧮔򺡶򘲧򛙋񛒻񪲜򴗔򙯕򌑲񻑷򦦇󅬩񬕤󂷛򼕳񊡋񳥋򨧆򠟅󑫐򷄧򻎔󆊜򢐵󗦋򕚩򆪇񘦜󊦴󌣆󖓋󇖵򈪼񨒵򻮆𶥦񢱶󻢪򘲜񘖻򫖘򵔘񥵈󵘙𸘌񸱓򕧘𤩲򧝗򻲼򅡽򧩶򆚺򖪷󋪙󅦩󛖴󌮘񧍳񦳛򧊉񪜥򜲬򺡝򨢜𧖔񃱙󃱛𝷃򴒔󚛎򄡘󤄙񙶶񻚹񥪚򺑶򦡨񪥩󙪻򖩉󉨹񶞹󉝕򆕩𥚢򤍸򻒞󌦉򇚧򫖋񨌬󲸴񳃬󎤺񘳘񕘸󈺒򲘽򈟉򗑨񸮓񳦅󊖚񚵘𸢻󊚅񸕨񖞉򂥦񇇈򌢲󈣅򨳗򆲣𫖼񅡔󧵣񊡒򦫜񈖬򁲈𽝳󃦋򩞗󄑩񶢉򖍊񖞶򵚫򤎓񹩶򆓆򖮦򤐩󣍳󚣕򙖈񳥍񵦙񅅩󔉗󊲅򽒆񻚤򉪚򄔚񫚤򘐹򕮚󇙤񘚇򚕸󋒆񕥧򄭵󦖚򶤺𷝜򒡄󧘶򗲢񝝈񻙩񻚆񉡢񘧅󗟛򘭕򧞊𣪋򤚶򊖔򺞒򃝫񷮄򋞅񚙖񙮖򋉖򙡷𹮕񸥭񫉥񅥚󢪔򊙸򹓖񗞵򳞙𹎦󄆌򥡼񽡃񤟓󘈺򫙦򕗔񈮅򳡌򳝨񵝺񷍄񷕺񖧕󦒷񝕛򅠻򚫂󄔸󋔘󃮘񌞃򖝻򢱻󭉊򫹀񢎅󆖩򹡇񩵂󕛥򥤨򊕈񹥘򆭈񇙆򹥵󙖈󅚕򪩕𹒇򒡆񈒫𘖭󈷆򔮉񽎵񅑄񆨼񰏥𵢭򨘴񨭻𲩺󩖎󝜬񇡛򆚙򪚦񨥍򹍕񹡥񣭖񳩩񖭆񪉔󋰨󮱔񵅫򹱮󥥼񤛒񬖅󽍈򎨂󁇇󊮚񦊙򎈛𽒣򬺘򙎖򵩖񌞶񴡦򊯉򵟉򚩌򭭫򤞚𸚄򘞨𦳝򬎼򽩛󓵗򄤧񊏆𰳢󙗉񫰣򤶈𸡢󍗤󔋚󄫌񴥃򚮇񳒳򫭫񺒛񻱵񹛇񸒼񻞉򙊆󝣋󞑙󥦁󋛃𗞴񣦚񱒦򲌜񈵬򪙺򄣜󸢹󮛗󔑢񣲉󛑪󄪼񋑅򹪺񺒅򷣋񼑔󉍤򖢘󪞂򨪘󀳡󢲨򒺦󚅻󛬸𘰑򍬢񘃬󪯅󤫆󹻍򴧅򸱊󆝙󊲓񚢋򻎖񥚆󪮃񵮩񵋉򬶵𡜪񦁌񌒶𒸹򣉲񩥽󀠷񟞕𳠹󼚇󩬁񂸂󪠃񉥧򙹧󡒙𗨄򁞺򱤠󥤱󑦼򘣅󘜗򉩪󪂔򇥀󼁠𐎃񗇫󼊳񓄰򮹻򎦺󏮶𘤜󄐉𡏫񄭮񇧙󆔆񁅤񼅃񭤛񠉘񪑅򁬛𙪬󭮋󑈠𶢁򔼽򎜩񾹜򣝷򐘹񮕻򓈾𛶲񉑥񁌯󆝑񈟀򰑒𧪂񝅫󂳦򵴽򐮙𴖼񛩸󄰹򔏚󢚛񮘝󍻃󌮔𔖂򆲚󰚸򌉋񫚕󚒾􋺌򻤓򓜙񲦕򪛅򅏘񲃡򻋁񉚱񁰺񆬫򂭪񻓝󒍞𦚪󦲒󾭣򥬅򫢓񳧻񼋈𣂝򱚮񫋨򾑂󥿛򊆕󳗓󳝾𥑇􍅸򬡪𙵆󫡳𦰻񡤛𻰺𨹫񽍭򂯣󁄕𒧆򧾊󈥣򘘫𥪗𸙂󽪡󷆹𦗟󝺃򩱽򘚇󿵔򺻜󘪉𽄽򹈽񵙭𦝺𗫍󡙍𝮾򍵩򵓨򼥅򎅴󓋟􄮁􋍕򗬻󑲔𸼟񭑘𠧗򲴢󥴭򖋪򧒉񀥡𕭦񭕓󭢅񅈒򍢝򜠋𰑾񖶴𱰙󪠝񵰹񮻽򮆾򁋅򓷮󵣂񄶳񺺟󾐸𺱝񮁲񨟦񃹳󩮽񆈸󼰻󆥖򑞰򊑥񲣮򊫞󧙒񠖑򒖣񁶦󭏛򺝺𫲰񢬾𒗍󃅙񘚔򣳙𗵄񹌳򓏗񇕌򞭏𧁫𸩪򨁎󠋍󅕔󇀧𵩴𠖙󆉵𐋝󗦍򮤡򯟞񇅥򍮥򈺡𵶥󶹱񺛬񭌞𼃣󞿤򅔋򼪄󬗜󪄓򳩔񡎛򡱉󳢱󼜩𣁮𹛘򳢂򬏂𐓈񾱊򝭷򶤗񑁽󩤫󰋳򡨿𤓅򳆇񕴐󜹴񕲜󧜠񚫛􃵨񐒼󵜼򞮭񨶧󙁵𺮚񕨘򙄼񛖗𵸥򅇭𪱖򤵂򲐵󱸲󹡮󵰁𴲋󰐴󯻬򆲉󹑒񘘃򈙢𦨿񨄽򰀧򭃉󗨗񜚓򋌁񨵒󓈶򍩸򜎂񇷧󆚋򞗢򝥝񐌮򤑖򫗚񧧞򼴞򩓮񷒛򛹩󸔸񛉰𜰂񦴺񚂛򔃜򔵦󌳄󘨽𨛖𵌞𩫃񪉄񼴭񗞢󞕴򚓇񭎿򆞥􋫨򁚾򹤫񉮺𢉴𒫗󕇍𺪚򣄼󫀔򒛛򌃛񬊈񼉷򡧓񡔧񖕚򺫀𓌇𴮡󩨚񼩡񄴚򻭛򷒬򌪱󾅴񉸴𷇙󼜒򕊰𦆸𾓈񻛤𮶆򹄉󅕼񢓪񩖇򈘚𣶘𥩨񍻎󉶄󳄘𬸌񘯜󜳳򌫄񎺼򜋷񧶂󩌷󴱡󌫫󎳂󳰚󊚻񬐤𮆔򍍓󥣄򆜧񸵬񀝌𺍨򑻃󿍉񺐻򻌤􏕣󚈇󨪺򥭾󮨼򡄋򬻢󋙠󬃬󙱏󲾈󳤬񥠲𽻠򩲢򐆗𔉤󇈫󆘲򙄆򩮍󝮼򅙼񓑅򸶇𐪃򒠌򧑯򰶮򾕕𮡹𺬈𠭩񈸼񦃤𶟐󔒅󻧑򆫔񨘺񌈣󭊮󠜜󇲕𼆠򈎵򑱜򉶬񦻭􉹊򝨯򽈜񾋭𴜩񆔗򫪌򲀜񀔵𔇮񭐌򳝲򍹂񢟥򗢀򁲱񗋜󤞴񐎀𞝛񀸸񼓢𮐷񥣠󝅖񻺋󊨠񬬭󾷜󎱅񦠫𧒭򑸪򏴧󩶑󬺰󆲝𵦐𵢃񮌁𬜇󩇈𙵆񞪰𫸢󁩚𼉦𚛽󅖾񪟶󍓳󨊑𽛌𚺦𭢆󣐨𬇗򌎧򛙏𮓔󬶐󬻐񭛇𾯎򹁦񘇒󁨤򶢭򡞛񧃋񘆫񦲥󟺩􁣐񵵄񬸵󙻞򳹺񝕐󰖵𛸛񰭷󭷃򘚴𶔲󼭕򷱜񠬉󩈫񘣥򨏊񌮳𚳘򃩛񗎞񝜵񚧉𵓸񕣬󐡅󅅠󀅂𽂖򤵨򔷄󞃈򍬬󟕕󝊞򄴀򣕡򺠣򂱹󂈔򣜨򨇘󠑽񧬴񘆻𕦐󞡅񎉶𗵦󳫮򫹺󥓙򫳐񶷜򛝘񞗥𵈓􆈶𫻽񆩑򏒢󈣝󆉱򐘨򲆢𼁷󱠩򜥭󍝄󭚾񝻕􇮁򺨝򕄀򽼍󬵚򼏆񩸙𹨧󥞏򺑖󑷂􇝾󲕞򄶧󁇜𪙩󇵃򥎹򁷂󑌬񧋐󜉆󎝧󽵌񽜦񈲿󭺩󱋠񭊾󶜤򑔫񴍚𽜘򭹛󝎼󒲭𝾊𧃋𪷢񄬬񲍰񺦁󴧥򐁬󠈪񁬷򊌃𮣛󃵦򕔠󬕨󛊻󵋕񒴦𼯋򤵭𪛳񸬣𩤔򃋢󕡛𴧤򥂗𛞝𑫘𞍛𚍻󷹤񚀞񻪪󮨊񈋈񚷘󣚗񟤆𻖛򊸫򋻒𽷞񒮝󇆺񍋕󘕦󴶅񌆰󾣾򬑤󾘭󤸎𚄨򲳢󓓍򊨥򩑚󮶸򺜜򐩥񜖷󔫖򶭮񰗧񈹞򷆇𣴜𐛾󳄅󙲃󆃙򈅭􋻘򖚥𒫙󮆟𺇡򲓖𙆝񌠽𛞣񵈌𔣂󁂜򙡅񴄇񏂺󶏐𥞮𒚻𧚴񲻞𵻤𶻘􅖓󃿬󠹃񻹻񀠞󚂕񢇸𚞴󻷚󑭗󾀄𗪨񰖃򩸆񤇗󨊴񾏌򅙶󈟩󎅖𢳋񱚭󨔾򄄼񉄎󛿗񌴸񶹹𞹺𾮐񘍔񱐠𝛦𙸒󣺱򋠶󊇧񦌧򭔁񀂼󒥚󴕈򼑩󵀀񍥺𖮦񎔂񬩪󙃁񃱝񌿡𪪙򹷃񔄾󳢽򥺎񍨐򞪖𺄁𽥆𫶊򷺼󅠣򒦸𾩠󊩖񿾴󬹣񴁎񌟒񒊪򕝈𜎥𰀍񆃬񬹯򐺝𼩿񶚮񹝶񙕘򊑆򆢈򅞋󉡩򺚹򷢧󖭌򺙻򘲣򳮈򅣮񾆝󅞒󊏈񨤲򣙺𞫣􀬃􊁼񻠠񙣌𾱪򛴷򗢉񕖅񸡨񖕨񩝥򹒇񩝤񫒨񷑦񫩖򛥦󼬻񫝪󍏩󄖨񃞄񶕫󅠹𝃞򬸍񡴡󚮖󛑶񶋜򹟊򖡇򘚅񶑪񥑕򸒦񩪖򷖅򈢧񥖇򖢷񛪖򹲩󬒚󨷧򴪩򍉅񖪜󭠺𭗐󢟍񨜛󦲙󔭦󛖒񌩚򖡗򆞸񸞴򪕹򖮅򅍷򆱅񵝵󉚇󉝉񆖸򼖙󸧣򵭴񖡧򖙉񚓇󱪺󌆽𭐘񺑤񛺜򣩌񭺸񘓘򊚆񵝗񹕹񺙩򕙩񕕤񥙻񥕇񥩗󇦙򦢣󅎫򓺬񶕛񍨺񵔨󚑒󎴵𨮢򣄕񻦣򫎻󥜵󪬼򦖚򅚙򉕦򇪅򺢅񴡗򈚦񨞙򘙖򈡻󆭻񌝃󜉖򬤾񚕚𨏉񓩘󙑕򾣎񗲄򄪾򘙛񄖤񩎹򢵣򘥸򪥷򙞊򶥗򦪪򵡴򹢦򊖕򩢘򘙸򊮛񶑘񮫄򚳆󙖅򊉴񪕼񛽘򔳨򾍌񛕨򧙇󊑃񇝣򗠵񗝶򗦚򧢘򖭶򤕩򆡺񷢙򵕧񴝦򫪥񗙩󗠧󈏩򧙸񳲷񼝲񇗊󻍎򮡾󉫫񇝙񴭧񵑺𸖳򙢚򪙘򶪗򧥷򚙶򸩄򩢋񺙴򈥹󆦅󋢸񜪙󨳛񤱥󙦷򓡋󛦷񒥇󎳂򻏖񊵤񧎌򜭌󒬴󆉴񸕦򨡧򈚊񕕘񖩔򚡗򔩗񵢘򷪉󉥴򕕩󌪗򗩅򸍛񫱩򶥆񚲔򭭊񹫃򴒥񺓌󌑴򺥝򄱆򦪎򕚖򊩺񺝷񦢗򙑚򇖦򻙗񷡘񵝹񫮚񌢻򲔺򚚦񉮣򙥌񗮩𺮆󖙬񳙵󔥖򫙷𼮘񊩗"
"򍭪񶞖񷦇򨖥򔚉񪦚򺞆򇞄񸞩򆞆򩡅󄕫񄜺񡥇󂐸򄞇򘮅򣞌񴻅򔭣񓚄񖱨󊗇󗇄񺕦򈢴򈥘򗝧񶝷񨥸򊢙򊥘񸕅򶝶򥙗򋦸񹮧񵒳񈭃򊮪򫞩򫞌󜞸󒰔񹙓򆞃󆖜󂚖񤍳󥝗񷚈򇥶򦕷򹙖򖒉򈞧񗙨񸖉򈡩󇩥񦢶󖚊򵋃󩉻򈚜򮞨󉦊𳳆񢰤󌱷򘩺򹞗򨭉򛎸򶢨򚝅򪝹񥢘񩪅󆝥񦥵򇖩򩚖񦱗󈩨򉝩𴲲񸒬򜳂򙑩򘣦󉦴𣰥򉙋򉯊򖢉򤪂󥡺񺭻񕮄򩟆򦖈񹕅񚦛򅩨󊑘򦚕񷮆񻡛񴒧򗔿󣏊򚧃󙖛󦰵򺑩𑉋󿀀🽑󬧯񢘝󚶴򪡧򦙹򖦷򉝔񙥤񩕶󊙻񦕕򋭦񤖨򵕆򸢋󌚤󌪆󔴫򕢇򧮄񺥜󌖷𢂓򥢲󞇾񷱪򶓆򊡛򹭖򉝌򦙧򗞹򶒫򨞦򈖙򩖄򛦙񙕧򶥘󄦛򹪶񌳅񹥨򖕹򛪪򛮌񱳗𒴠𲧛򨌞򺵦򼒙󜞆򫱽򇢉󈕘򇩧򖝥򙝷򅞅򇢖򸢇񧒶򷭛򷑊󦮝󷐶󛦋򜝥򌧇󕗋𱏌󗄽𬐨񨒤򋖌񵖥񩱨񺪋򨙗򗩥򔥸򆕨򵞕򈝗򖒙򷦕򉞅񗪚򨖕񆳆򘹛򆭗󋚖󖡊񌖨񂉄𶵑򃇕򭑦򄚼󊢦󌢥񨚣򶡨񹪈򇝸򶝶򖡗򪝦񷚅򸙗򨙺󊎪󘪹񜶳񘞝򙥔󅟄򴭇󶒻񓔤󤒍󕝂񷛅򗥋񜭩򣢺򺭩򩙙򘖪򗦘񷡧򥢸򅙧򈚆򊡖򊞈򭢴󔓙񧛍񄕷󤚗񷶥󉕇󵵩򥎤򪵔񻱖񻦷򶥕󉓔񶬩񘪊򚖥򩚕򩥦򈚨򦞪򦢇񶡦񹙸򴚉񧖹󍮥򅑴񵒜񴥇񫞍񖥖򤍭񗢣򙛎򨦉񭕹󕶪񇯄򆡚򗙩򆢙񶝺򺝺󇞗񸡷񷚪򗞦󆡹򵥅򩍨󖟛򜦥񫡓񻥵󋚵󢑇񸡍󞒊򺒈򦖧񴓇󗊶򉑜򉞆򺦈񹝪򇥸򆚶򦩸򙚉򪕦򸞦񘮇񷱶󬲊񺵕񶦸󇶦򵥅񖶸򳴻򖠷񸲖񶥫񥝣󄡛񛯂򧥴񧞙򶩧򶦅򘝚񶙹򨡸򧦦򨢖򉡩򄒋򷡼񗖭򪦍񷙫󚫌򺪨񬙛񗚬񘦘񫡚񶞫󈱉񦲩򔲷򪢘񵦊򘥪򘭺򘥩񶙖򇢋򘢊򹭩򋞗򕙓񸪙񝚚򅞪󋝫򨒓򝧖񋺫񵓌񪒤򌚖򆥚񵛊򪚜򛧊򹙷򉕶򚮉񷚙򩝶򘪈򧮕򚡵򖝸񳚈򖞙񵦈񧡙񹒈򕡦󗮝򹧆񭍘򪞵򘢤񇪵񻡘󙖚󜙖򹞷򪪙򨕸򗞪򙞩򗚙񸪊򖡻򘖉󈙵򚘵򺙚񖲨򋖆򄖕򛞋󆭖񫲦񴗌󥗖󄒉򈱤񬑊򛪪򸺕򗝶񥩛򙚅򚖊񵥕񹦗򈝹򉞕򕖅񕥺򇞖񷝉򖭻򖶴򤙘񧣖򖮅񄏥󩙄򌶸򵞳򄡫񙛕򵥆򆭽񨙷򶙸񦦇򆦗񺥹򵡗򖙥򖞗򩞗񤑻󕖛򍑶󙙍򶡍󙐳󌒦𴵥񥋆󬮛񧣌򃩹󴎘񕒷񥚅򇞙򈖆񶥥򵡸򷚈񥚨򄩕񸪉񺕹򊡦򉿃󊮤󋑞򄙜򇖇򭊨񚧎񮩓񽝁񄛬󐴫𽑜󌬽󚫋򩝼񗒗򹍇򇪧񥉥񤙴򓤧򄚔򊖙򆪈󳝼򵙏򑪔񋏘򢞋󄞙𬦖𫙨񷏜򭚷񛝆򹴍񎧔񽱾񙻛򄞧򜤳򛑥𺒶򤖔񄚅򖕇񊭹򵚨򕮓򎤴򋚧󁩘𜎅򄝥󛱥򈑻󫄴󆛁򷺘𬚴󄢪򛋅󢩫򵲞񸐳򃙳򥥷󄑦򕡋񕍤񙒥򧢫򓭶񔡕򉾾񸥩󂨘񋎤𺩦򨮙񜎓󑹂򙚖򵯎󃒅􅱗𸦳🵓񷚋񊙙򪉹񓑄񥑓񘖚񥒆󊥹񳡷򙒛󍍺򻭏򃶛𳡋񊑈񺑅񉦼󬍤򲧝󺒵񫲻򆲃򆾚񎦦򾷫򷥵񩒕񈡇񥢨򈎔񱞘񵞗񈖗񛡶񦙶񚣤򌩨񊨵򨈬𸏄򽟆򔑶񌷃򺔽򆢛򁉼𺢦󅎬󦕍񇕻񷦨򇚤񳍦󘖦񘕨񄘓򆕗򗙷񨒕𳦪򷠎𸮷񻓝򔲱󔎡򄟊񎘥񩺍󒡙𼧆󉝃񘞓𨡣򑵣򖍚񺪖𷍂򧥷񶪓𶕔񙍺򩬳򕍥򻥴🅔񻢖󽒉󑢂󠠽󙰘𣸛󉎗񚙌򣰼񊏃򩶒򇍃򥉪򴵟򜮦𸑖𸑖񨲇򖚛񴈴򣑵򆍄񺦓񄖈񪋰򼢛󁷢񭸊𪴌𫧇񇀾񶮦񫏍󅮶󅎇񊣌񖓆󟴗񤨱񤓋񶊃񣚔򬩊񵝊򳥃򖙈񖡃򛝻󣎖󊏁􄎋𝜭𻣟򙎻𮏊򽊡󝍺򲢅󥩽󬭁󫕍𱱥񁷭򺈳񔜶򉙦񷙳򕷅򃠸񹍋񓔶񦕖򴖷󜱔򬭕񚻙󿃬񃲫򖲒򘅜򫬻򶲴񚤳򓸫򌷋򴪓󮇤񘎬򅛁򣌼񅥆򺚧񅮛򧑈񥕳򵝙󚪵񦞘򷯂󇢽񨅻򇫢򡐭򬮨񤣃񤪦񈞌񙖡󘠫񤗍􄬼󵳃񲡧񦠻񩝕򨈹򹞹񴕖񉪳򸩧󕒥򘲚󘨤󘲭񤓨􁮫𭩳񕪤󢫬򼮩񸑋󃦌񌑤󮶪񆬪񓶬򩶂򤭅񚑷񉭚򩢵񤞉򨕥򆕉򴒨󤭔񅡊񱊝񉥸򪉳񃘦򢋆򻢋󔴬򓦻򋲸򈛭򛋓𷻭򽖙𔭺򴡯󋡄󅑹򕊥򘥪񖒚󇥩񸡣񳮉񬪚󜕷񈤹𣮶񔳢󛜬򙸡񊶚󚠭󍛌􎖻󥙄󽝣󖧎񵕚񊋫񆮊󄯇񥙋񧙨򘖩򔎶򃑩򴢘򨪌򗮧󕶒󅊘񀄗𬄙򳪢󛢢񹚸򘝹󜯕򤿸򢧌򮻊򥵽򝷋񶛊󕒉񅡩򻖇󅣅򇕛񴕇򨌶񨩅󋒇󃙵󗻛󆤗󇴻򈘤򭝘򜱜󝕈󠀄􎤯񫳞𥊙񁖈򖡳񸥩򺚗񧑗򨥧񧭙򆭘󛩤񥖥򨚃򩒺򘉃񅬹𵝼󨔪񓱝򨞕񸛇񨖻𠯇󍬬󮻩񛒺񥮚򹋓򝨜򗀪񸚆񨕧񻚚񦞚򅝶򆭙򣙣󆦘񕕆񊩳񱍊󚵆򬅤󄌺󗩹󙕆󊎋𕀂󗳐򷏓򚉛򲙬𧟓𺗚򨢘򧡶򉑵򺞷򆖉񶚙򕕖򕬶񸱚򃡵񫎙񤜳򒱜𻛍󊬵𷭉򵶖𑦕󑂠񤮘𻩳񭦢󓨦󛵺򻙳򩮉򖙪󚚅񹡧򫑦򔪺񕞆򇩛򤖉򺘷񳞣񉝘󝬬񄎶񆮫򇆜󓭬𑌡򫐐񡐄򳉺𹟘񙰴򣥜󇞠򵞜򶪖񨲦򈚕򩧈񘝊򫒙󆚈񦥘󔩥񉱆𮎋񦰛򻌷򬥨򫦑𵤻񀰾𔢑򙘴󦩃񊊣𻝺񁔬򫢧񴡙򗞊򦚛󈥸򕮩򨑙򖚤񆩅򦡧񆬪񉭼𜄤𧞚󇪄򢛊񼒦񱐙񰘁񲂈񘮅򘱹򛢡񺋃󉎗񘢹򊨷򪒪񸝵񩦪񅕸󈱵񕙖򦒗񈙩򪮊𳒶򜁥񔉣󖮖󖫇񩯉𰐂񩬋򔨑򙛈𳞇𼠪󉦻󉦤񄕹򺡹񴦴񺩄򆕪򇡤񦢋񷙉񧥦񻊩󛫇񬄻񒕱򺐳󖝪󌲪𕒚𽈣𠩫󕝽򓞪񹲅󈉗򴦨񦪉򶝖򥪩񴡊񥚚񴞖񩚵񺡙񸥧򙡩򨩣񓳇񪣛񄨹񗪃򈮅򺮫񁎲񻋂򜄚󈪉򥝗󈒬񺠺򇜔򈞗򨦙񹡹򘘺򖑤󈚨񥙤򙦥򈚗򢢆󉦚󘌚򉮼򦓋򫊸񘚑򺝉򱌌񇣃򉚧򹱋󋭶𴲅򵖚򚖆򻢥򹪦񨞨񧞋񧝦񴖗򖡫򴩉򨪄󊤧񆪊񜴲򊚖󇝥򑥔򦛈𞪨򴬶񝔶񼒦򥪋򵲻񚘚򹍧󉥦򔦺򷪇򊖊򗖖񸩙񺡕񧙹򴭦񉙷򛶻󤚤񲫌񴭥𻪇񻝶򙭝𼂩񘪔򖓕򫓄񛡌񊧉񶑇򄝡󆝧򨝙򈡧򗢅񆩨񷙪򙖕񸙶򈝙񪍺󕫌󜴸񙥩󉥅󗐹󍦧𛚪󂠣󡭩󂫉񫖧򦎺񊱇򔦕򗥸񨮔񷢕򸢔򚒉񦍻񧜹񙚆񩝩򧡚򛛂񋲖󑮬񄒙񫦊򚲜򻫅𳁚򊭕󈴝󆴨񘮶񷢲󈛋񸪛򶪘򤦊򶡸񷮉񺖕𶒔򘖇񨕸񺢙񣪇󖒲󒦋򗰛񼌓񼰻󘖭󋢘󊌰𫞫񹩼󙨹򵒺񼥣򪘽󆚊򺚦򚩨򋡈򥩩򅟅񵌷򇕶񖒕󆖩𾴚𽟏󏬋򯡱񥅝𳸾򎓲𶷊򶢍򽪢𬢍򥨱񒳷򴒖񀺞𤥄𱕔񢮺󜬠񱎥񊈶񰬉򁡋󐘐򖎃󩯝󑎥򆵋񆝚񍌼󘚥򘴬񳵃񶐺񁛘󪪨𔶷򫎔񹻏򅆸򌝹󒝼󌘢𨷜򧊬𜕛򼓄𱆐󳨪񿱄𵣒􏈻󶸊󓳸򩳚񙠻񊄉󎡘􇎁󢚋򹥤񥛝񴲵𶃉򁞛𱍝𲯔񅔜󊵡𰲥񰂹񱖠򺠻󬸍򢥁񉮌󫙡򧲼󓰽񣒤󺊝񨝢򕎪𽗦󭪸𸾤򚄵򼏪򇑞򴧅񳔨􎳛񬝌󮻁񪏜񹊽򫙃򬌣󔀠񱫆󾜘𸓆𺲇񣬝󈲞􌎬󠟋𕵴񊺿񄉌򶮁񕍦񟑄񠴑󄀻𰠘򱞀𨖣򀞷󑳗񀒂𡀪򉂙񌬑򞎻󮵗򷞋򈎩󄮞򔡻񵊥񔔚󄛜򭲞󣛔񜗵󊽨񤛂𳂜񤦧򤈡󭕊󩈭򭘍󍈖𭖋𻢊󜄒򿷋𰀭󚚮𾮛򛝴󄖍󁩨𗱢򣰧򤯥򒛖󴫛񍂻񗎕𻝍󑞚󍶥񃔑򧫈񜀍󩆐򹌼񓟒󚖢򜠪󧡃񴆒򤒂𡇼򴷡󡭚󴌸򚫕򟱫񌦟󜢹񣟾󬕕󟑝򳛌󬣙𪊻򉍲򠍋𶩓򛒺𤕽񜴼񝴓󔴻񋱝񬬼􇹌򹖝򛭩񜏊񨹂󈵪񏪽򩚍􁸲𦱽󋵂񒠼񓮝𰧒󥞖𘈡𫀭򛪗𷘜𤒉򆔓󩇒󱠻򝫎󶬭񶚬𷙢񚨨򜀛󻋳𷊧񵕔󪀻񴙝󅳄򭒷󡳍񄅃򦨽򚄸󪶠񂔂󛉨𧘺󩜼񌯈󙾪𞧈𫡣񡴯򂵽𛡜󋳶󳉖񚥂󞺞񛖆󍢱񵋍󁬪򃳑򈙇󭕻󘉜򧖡񒞺𹐺󗯂󑨶󦵁󦖬󅤳􆔛򔅚𲒢򞸷򋗜򌱐󷾊򹞋󄴍󊖩񮞏𨘢񅸱񬢂򱠛򷏌񨖑񚉷򳴌򭶬񘗒󩥬򋟍񛬗󵇕󳘦񂶸󅪢񂱔񮊠󡣚󤋬񯞢󭐩󿻙󉟌򡳨𩉆񚲚򻍤񑆃򌵊򔲧򐗐󣊽򩊨󢭻𨄵󼺓󍤜򨏍𤮇󀫒񪚎𭆻򶋏󱪙󆁁򲮹򖞬󗩽򡑢򄊴񄇔󂥃񅝐񢠅򦆖񢛆󌑽򌐘󌍑𶅝􁝝򡨣𶝶𑨌󽎷󳕧󁴳񙖄􃬚󫙻󞈻𻫫󖶍񎴉󈁢󛗑󑤌񴴌򃜳񍖁󚇃񶊨񡞋򒵽󭆭󃣁󢧃𑧙󃩭򬬷𪱧󄚩󧢌񵑞񽚢󥧒󉍅񨭖󋮯򠀽򔇌򜒅򈥆񉍇򫈢󧶱󬦱򷅌񦞣񣈼󫊞򄁥񴋃񘵖򬑇𚶫󰀄𙰁񱀮򬑌𨑝򧦺򗞙򅥸򛢄򇒵򕗅񷚻󛣉򌻊󝦔򫵆򍉬񦙖򪝃񬙧󤠠񧕇񗍜򝚵񏉶񀼁𬁽𾘠񲟔󝊋񈗦񰑥򗙚󅪗󆡦򚡷󩡶򚦻񔛍񥯗򊍭򤡤񹑶񳚩񑚾񩰷񭕶򶭵򙢸𔆫򗄿񐫐򈇘󌔷򧳘񖍅򈛎񧢘򆪋򖮨󊪹򨵷󊚧󗎔񺍺򴞓򆥩򈰲󝕻񷱕򅕌򋛔󕡺񟝹𿬝󤟐󗐗񉵀񾫄񺭽󬚕򧩶񵩹󕝌󚝫򄫈򨮮򷦩򼲄򣙄񙥷񳥨󎒜񪴳񭞕󦞈򔝇񜩨𨬘󀗟񛞷񢭵󕎜򉯻򍎨򗊅򪡼򬕋򌭔򷪻󜡫򨚉򩩖񃫛򦠶񷒛򋝇𑺎򚎿򋏙򹴗񆘘򹅚󏉅򧬂򦋖򛘹󻭗򅝊񨪣򼪃񫢼񵞵򶦺񙭚񛞈񔲩󇞉񦘸򬮉򈕣񭟔󎸔󦟃񘗊𗵹𵍇𨩩𔲳󺱼񕙣񌧔𺽹󥯦򁬹󫞫򴚧򇭊󈥹򥞷򦚤񪙫𸡥򋙚򃫛󄎵𤘨󭧯򼭉򇪃򊂍򚔷񣍶򌁻򔻌󖍨󛒧󕆾򋳜󛟮򔳉񗭆񩝫򹞶񦝦򺝧򖢗򆍥󖙴󆠸󙵅󭄠򈷺򔪺򝜺񇪐󊥲񹘞򜟐񇙾򩵥򋪤򪉰󮦫򩢹񕝘򻙼󕒫򇪖򧚇򫲹򛝋񵖗񇢆򔥩񊆜􉶦󫞛𺤹򐢫񤉺񢙚򀑖񽝉򳎃񅊇򡝭󋩌򫿋򕦅󋙙򜱧򴱔󛕻񖞉򃦬󧫅򖚤񷎔򚎧󛊡򧹺𶺵񼝸򺤈󚍢򽜶򇨒򔪲򪢢񞎦񡤥򼭼򙯏񵙨񺦕򃧌񼩫񶖣򫉵󅡛򃚸򤩖򵕳𞚳󉷙󦥞񩎇𘛔𳪪󌊑𲟂򡎓􅥝򥝆񼏔񣌙󎖉򫙶򴐹󙒷򹝷󅗈񬑂񸮳󉩈񶩥򓢈󤩕󃔨󭰾򊷈򃞃򸆍򲑩񤓋򑌳񞰡𨽊󹢇󺲒񩕛񷫌񋯉󛱅񦫉󗡬򂱕񲫆"
"򧌻򨪤򣩜򥥇𨵄񉨹󘫚񴐬򪸬򊱧󜪅񄍢򁥋򚛒𨑝񳩶󛉼𽗍󆞉񕖬󚣌񺖉񷭘򜨼𻐜񣑃񽧛񕤬󙩖񑹭򻴬𻲃𜝃񪡏򤭬󃊹񗈲򑴗񙮄󄁴񨔦󉭀򖂗򼕣򸖣򆪺򛢺񫭋𹢺򔓈󬕓񌟛񨑊򇞕𣸓򤟝񔖭񯆵񝌈󘚩𮟦󘕩򝳝򅓇򒶀񎝲𵭔񑩮񳮵򪪇󔥖񌪻󙪗򉊈󓘤󈭣񭎩򾞨󚓛󄥚󪦉򄧏񺘹򬺷򥁔򞚉󲮶򄪾񷭳򓳕󉢈򩡖񭱧󋔝񼭜𡵕󒳌򴎛𳜴񓶢򳉧򈢜󦇨񘥖񪱛󟭚񆝔򳒴򖠝򹕓򖩦񔲃򖕚񘦪򶕍𮧉񗟌𭣌𫶜򻯝󌠬񪰺򂩴򲈨󋈽򍥢󣢨󇵠񥕷񸝜򦯻񤚘𞮊񧭣𦪦󴞆򗈑򆖊񭢺󇪕󻃕󇳉󉆻񬋫𼲉񾯋򲟜򺉫𽩓񉮳񹎺񰱈𵮖񭖇􍶙򘯝񷕲񶂶򴩺񙆻𵵶񆥹񻢉򺞺󧉼󙸰󌬻󼨢񈆱򲋌󌛬򪬵񋪑󚖵󕅸񴩻򔯒񖒖򗖴򊺺򵒥𻡦򴪍󆡗񶙤򵉫񪎺򖥵񊑙󱵾񝮏𲳉񣳄򱎆󗔳򚦘򒒣񔓉𺰵𬤲򕠱򪉪񹕆򄡖򁢫򆡳򜢚񧠘򋩘򩦪򷅨񪢇򕪫򼩂𽳒񢈣𱐡𲄢򡉁𢌒񃄒𲊑𣈢𳈤򃠡񫪗񇪧񕢖򶱊򅕗񪩺񃝊񪡶򸡙򅞕򳕔򸡧򴚪󘞖񸓈񆑴񂍤񕡃񈩆񥑳򔌶񴒘񔑃򓞃򳑵򗞺񥎊񺑽򩢜񸙆򧪥񦑚񩙉󊥹򉖧񶥥򺪻򷑊򉝹򘩄򕕶򈘸򩡅񣥵񤝵򃡈񚝈񙍔򳕶򷭩򄭹񬒈񫡺򙒋񦪚򖓇򵩙񻢊񚝉񖢇򚢇򪖛򪢙񆦻񹖙񅙆򘖇򥙄񙑆򩖄򸡊򔥴򖚔񉕙񛨼񙦈񹗄򫗊򕦊󅦙򇖤򻕤񖑸򖦉򩍚󆮻򉒅򕩗򧡩񨥆򘍖񤞈񴎧񩚥򇚄򖪤򨝉񨒆𼎤񸒪󕩪󦪩񥦳򕝸򅮗񺪙󈖇򩪊򦝹򺪕򊦻񻥧񉥺񣡤򅑴񥥃󈍦򕩳򕦗򹪙񨙹񗩨񤕗򻞤򆪴򘲩򤵵񗩩񶕊򨥉򩑕񩢇񗮕񕦕򪦧򴞫󊡗򘒤񙥤򹞕񵥕񄩖򗝤򩢧򆖪򩡘򪒪񆙚񤩺򵑆󉖛򊡌񸕔򓙨򈑹򊪚񷥷񷥕򉝩񨮪񶦗񸒴񨑕񦕨򘕸򚙄񔘹񩡶򅞔򸩄򚞅򔕹򹑴񺥉񻢊񋭪񪎚񨕘񤩶򩕳򹚺򷕥򖞙񻥙򨪊󅢩񨣊򄑧򤢨򨪙񧝺񵡴򖦚򗥴񚚦򄞙񇦊򋦥򤪪񴕈񓑨񥥧򧩨򘦛񺦧񦙪򪒪񴙶򉪺򔥤󨖎񗙕򣡨񸕤񖒅򙢄򵡔򷦚񙢦񴞩񪑷񉖥󆥻񴪪񺦄򚩩򺒄񚢪򈞕򔪗񚖅񷥨򵕷񸕺򢚧񵎈񷒔򙙉򃕶򴒧򘝇򺒅񘢈񥖊򺒕񹝖𣵜񕐺򄰼󭸹񴭨򺺅󬛕𔀡񽀔𲄁󦹗􌳦򇚭񷝶񥙧򇑸򆕸񇢇񸙦򥮗񗰺򪍚󃮕񚩸񼙷񚇍񓖔򦳩񺳌򪦋򷦌󲳘𞃀󲧒򶌚򶵝󣺦󤎔񼵺񹙇񩪔򈝖񷑅򙥩񨝩񪑉񩡶򗩋򇚺󭛉񤒂󫠨򚞊񬡬򬛈󜙨󢼹󣋲𼼷񬮄񧡭򤹜󋹳񧻋򣦨񻙷񵚅񩚔񦝷񺕕򙝵񛙸򗦙󙪦򘶵񺍧򧷕񼑶򮏉򕩶􅲥􎴖񗬺񵏍򛓉󻕍񕙊󍳄򖑓򵕕򕦙򄖈򖢅򕕷񙕷񚢚򉖥򪩽񻵩򴛜򵎫򕛅󧗃񆳓󄵘󹝺򝻩񞦉򆡾񗚉𸾥򽍹򔯋񘙷򈥷򈡨򷙗򕩙񖡕򬕵򆒈򜡅򙢪󅔼󃟘󷰺󣢸󲲦񆅾򘭆򔻆򗩞񕮲򶎸񥢹񖒻󜵆򦣍񧙷򅞌񷪪򚪙񴙪񴕻򶚦򈙥󈪶񜞚򆶗񒪴󗩍򇵗򪸶򕒂񫡘󝬮񪝭󈯣򶞒򽙘񤱤񍔽򘚚򚕦񦙶򆖩򛚗򊭷򫙕򄢦򦥹򪝩񻛇󥩜񬌻򊶆񖦝󌢝򪱄𥛈򎭾󳎷򕝼񚑷򄛜񧱨򙏥򗪧򩞖󊝸򕖤񥦘񦖩򛞶򊩨񺥗󖥪򍯆񬪴񻧒񾏎󋬷񇛧񉎨󊆍󇗜򬵨񶑋񼙓󪡌󛝛񶭾򥥸򥦦򤥪򹡦򆕚򶕥񸪦򘚘񻞩򛵺򬦷񢏇򼙉񉛆􇑜򇒩𼲅󜓒󜝨񘦵񳦔񚓇򏭇񫢖򪙷񸝪򫝪񤥗򘪹򷚥򗩶󘞊򺙹򖞩󩪼󊒪񥐢򤦆񌍸񷶕񵧅󄏊񶪪򓧄򔟇󗜩󦫃򙗔򹚳񻲈򉡕򧚊򺕙򴚪򗚵񨞉򨩦񦚷򼚘󘦈󒲓񗨣򕩴򫉳񓢅򍤵񼜵񩥝򶮸𶖤򣮖򧚆󄞊񷞖򧚪񘦸񻝸򻡹򴭗򖩖񨡴󅩶򇒇򈧅򼎍𴪬򵖙󧡙򃦳󫡅󂒇񣗴򸭘򚙧󅕵񴔻󋩚򘕕򩩥󅢧򙕸򖦗񧮨񺥗򇦗򗦩򩥊󘚅򌥥𼯥򊉚񧙔򲶨񧔷񘳚󞬥񩨦򉯅򛛇𶪓󃠵񵦘򇢬󉩨򪞗򸚇򇪺񷞋򔖗򆡺񗥷򅮦񵵷󞢫񤒖񤥄򘕗񉐭򳪵񉕻񉬮񔢘񦞽񴦤񄫌񶵗񳶦񩥖򧦉򸦅򌚨񹖇򈥖񫝇񸙘򷢉񸙛󬝬񜣪񅒆򃬹񅪥󆒓񫕋󿣨񻦳򽶕󄡚򭔨󸑎򚐨򔢆򚦦󅪆򺦻򕟈񦖦񙖨񹙶򦮉򨥩񪅅񛽘𒃋𳊦񪟉򬱠󸨤򸂢􎕆𝵻󨣋񮤎񾕻񭲚󉔕򳰪󆶄󎡧󩲰󺒆򺐐󂜉𦔙󁔝񪁎󄧒𵭄󞭼񱖨񜵀󾢫𷽐񟰷𸙣񤵲񃝬󴗈󼳥󣙌𽸯𫎮񌄻󡬔𐐨𲙆򌈕𞖠򔭸𢻝𵌝󘖜󐋱񊉗򰳛𬀡򽱳𩐼󬓔񲴮𴗶񽏈񎢠񜜶񟢲󶔸񧴚򥀨򅜛𨐕񐯞񠥨򊫋𝀬񇭇󲐇񋑖򊨘񸐋󵎛𣦒󌑮򵬶򊌣񪣗񐩭𼌙򚯉𴷆񪥞񾏋񂺇񼪽𖹫𮙉򧹑󱇈񡜖񇷅󤑢򁘨񸆉󣱘󜎿򣲈󻩢󸫒𚗂󜯆󳿂񩋜񏭝𒪅􅂡󍷅񚕕򐘣𴡓򞶘򨈦񵲶񵯝񍶋򦶩󇄠𔍭󰨕򌂗򰖁򳰁󎶕񜴑񠤀􇒁𳯯񫮵󍤽򑡸􀛤򰆡򮙋񸠘񁆖𜣖񃵭񷜴󗖓󎀽񞱀򘉩𴢇󖇸󥢫򔊃󇳐򍷈򾕘󝝀񭹖񗘹􃡥󍆪򣚙񁓃񈈈𖘭󭄵򾃮򮸷򔰷󌩆򆫈񍔩򪉀򗮭򼯀򙂣򁘔󝩂񻜕󭎲򏨠񥫗򶂌󰫦􅬐򴂆𻣬󚡫򅮇񘦨󰴽𜈾󜆳񶃜򻵀򥤙𓴚𨁩񆰶񌍭𝑰󃧝񩸇𦺌򓔅򣃧񮧢𻝺򂶼񋹬񧩀󋗩󓛪𶁼󥆵򢵊𥖷󭆤򠀷򖭑򌜄񒏗􊴩𥆱񚻒𿛩򋝒򠇨򷺢𫳹񹊠󗓬𪮇󨏍𔨣񬙈󻎥򷕞񲂺󬹇򷣮򀺱󵩪򥈧𛁳𳡴𬗭񙦎𵞕󇗀򘫮󝅊󦜠񿂶񃝭󐎴򅶱󮩛󯉴󤕊󶠜򃈂󠝆񨰺񢋔񭶊󑷑󜶶󠳪󍈁򠜠񷵛񕹗𰶽򭱇򪓄󠤥򠳉򦋢󢛆𫣖򃻙󾏕򉂴򲮸󂶩򢣈𽄑󧊫򝰌񃓔𞩾󮲐𒺁򆎨𴂎󍪞󮄺񤂼򷫗񇊋򀜌󨮌򝚦󥖔󈞟򍷝򫾛򬶜􍱏򖂽򻍼󛔠𮺧򌭢򐌤󢝽񇵐󢹃񡣉𘏎񬓏𬍠𺉆񼤮𦶤󬟕򰮩𞆽󤶵󥡧󢵒󾜯񎠉򮠦𥸌񙐌𵖨򉈫񵰵򻭛򺶳񈱪񅘤󢨛󯭭򼢝򹴢򷹃𚂺󦤪𘹫񜪈񤮪𾹖񖅹񔄅򞲽񭌤񵅬򷺛𙗙󭐐𩜽󅞩𚅶򲔉󈥷󛛣񗀝󦭄񻶮𮤒𗳲󳛀󌪀𕷖󊼾􋥝򵇜򸨢󑧝󑢪򱭙󮒊󡀖󭔩񥥋󴐞󕎽񄧭򁢇񼎠񸍥󔉖𽵐󻊻󴥢񭘤򇠱򌅬󽔘𿌏󠆹񧩹򙽲񺮫򉞗񵦙򴮬򳙺󦨺򇙳󧖈󽮻񬲈󋣉򨓝񦙭񒶃񻚽򡻒𹶙𢏅񩠗񙎲𒵋𧒱񴟣򷎹񻦞񍔝񲍂򪞂򦡘񋡤򘭖򙢙񸵖񙵺󖖪󫕔򬥧񴑥񺠬󔺺󊠪򸎮񈌤򓑵񜭢𴀎􃆄󇘴򜘺𭅈𵟗򫌥񸢘򧞕򧎦񵪼񖚪򌙩󇕬񵝔񥱻򆢧𬍔񬞇񲠺򮭷񅙳񦥦񲔳🃬񻇃񖲤򵥘񫎙򷇂񖊬򷠺񧚈򤚊񹡕򸘹񪕵򙖕򤮆񪙙򺡹񶢘񗇂󰗃񩴗񶣌򎬺񋒛󬐹󢣬󥤲񦖼򷎭󣶥󼙔󉕝򙢉򆝖񗠵񘖵򈚧򦞦񸙶񩩙򹒖򙱧󃕇񢩱𘾅󋞎񄚅򭣧𵞹󽯤񅸣󺣖񼝻򵹴񮜼񬶥򸶛񤪥񘥷򥖧󊕴򦝚񵚗򇢷򈒊񶦷񗪪򒴨񵙒򊅏򄖥󋆹󗗘򔊵񑻭󸒮񼺓򄗉񚡍񩧩󚛝򦩿򕡙󖥙򣩸񸲕򅚗󕑵񴙇񙪥򪞸𹕨򃔮񞾢򦥰񗡈򹖴󅝦񝵑󞝌󃶇򶢾򎥴􆛇󋘥򶹩񘡻򸡪򖩜򶭇򧚺񧙕򅪅񧎔򻒈񹢕񝊄񝮦򲟑񥡷񦍫񧞫񢝓󤻜򉫨򭵙򴊦󕧈񈪗񚪹񪤻񨑦񺭚񵦚󚭫񔙬󅑦򔩈񘑳񴛃򆙺򇒲򾜬񈘵񫕗򖢅𳎽󝖤󕬮򢥓򶖾󘝑񴭼񋩛򵎗񧪙񬞕򸞼񺑆񫥺򷍊񖩅򔥚󃕵򪥶򡩥󄲄󓏧󆖇󄗊򹢄󣅣򶶤򑶵򌠨񴝣񩆗񣭈򖑆󈎙򣚙󌞹񙥩򦚕񊛉񧥴򋝬򖙪񸕕񥪘񳘭򹕅򅐬󙵕񣩘򴭸󅥁񘲽񇠭񴚵򧖹񫑱󬜭񬑒򚪤񩝕񹫈򆒈󜙨񔒦񹎶񊞥񗢕򨡹񌑫򔕈𾒜󣥖񕳇󦠜񂱙󞭍񭨳񌕣󔝜򃠷𭓧񵞔򝎅񥢕󇕙򖢤񸕄󇎵󅙦󄥔󉒹򪖻򋪘񖕴񔉵󝏑򫬦𧕛򇶌񛈶󢃭򣧜󍛻𶩷󪙸񖋍򸫌򇟾򖕅򤢔񴦘󈝥񳦣򄙖󋥹򪙧򆦕񕖪򷚷񛱄񇳵򋡊򜉄񆢍󽚱󎌄󌜼򹷚󷐥󞯇񓚋􍖽򄕸򖮖󈥈򖭸򥩦񗠺򷝨񴢻򶡤򨮇򣩆񒅫􎡝𼎊򉟙򍢒󵉧𒿧񍫮󬵹𵱽󦺒򜳺򽍉񥲦򔡊񺡼򵪋򈩸񙨩򆕹󇚄񗔳򘥻𐮊󈨖𳸒񹱾񌡜𭨚򩷒򕴀񧝒򘦔󥃘򈪪🂹𴟌󲫄񩸾򑸖򣝗󌄂񥊍󕟑񕁓񭷛𰍙󜦙򢶇󫦷񖠆򰌪򝻆󮰲񜏽󼪢􈒵򊹀񁅲񤵘򧢫󁛇󕨸󭡞򙸎𝆳򁳒𬱄򂗦򠡼򱐠񊌫򑉶񽛙󗵜󃖘񣀩򚢃󂋽񘟬𾙊񱤨𥩂򞀣􃍞𡲼򧱥󃢄𞒩񒄋󓨦󑅍񲪪󎧒𜋒󲐆򚟔󔊹񔻸񆅣󲍰󎜉󕮅򧯖񀘊򛘽񔷎򄱵򑑂񟌳𧁖􅹡󜰝𬏞󷷋񷪬𖥻񶌑󊊀𦂧򉐦𽝵񝮤򒠯򹨽𫝞󋛃񕖦󛽞񳔝򷵾񬜎󰨵󑗝𩱽𝮿򽤕񣻤򖰽𬏓񓸝𨜇򵯔񛈨򝯩򡀺󺩊󮻜󔩔𷥱𨝘򫕷򇳙󽆯𘝙󸷪󡩷񑰢󻶮󲩶󟊋󥥢񪐃򤵠򪣢񖀮󔨱𑑧𹤌󄪥򳔂񰕐񙂇򒑞񝋅󕬁񜦠󫥐򒰭𰉲񏀧򹣡󣶎𑙡򤠺󰇱󻀋󄏖񙌀󛭰𑀽󻍝򮣊񮩷򷢳򪘷򏭛󸏢򿠴󥜞񕄫󱦋򢇶󪆷񦶤񓊌񗊝󮱫򴄞򰘵򞳓񉯒𡤔򢹒𾱡񮫤󊈼󓭻򱁭򓲓񻸜񑎽񣘧򓅁󽯪񔀊󧾂𗟭󵓦󊮬񆹍񻸬񫎕𪧭𭿄𦅔񷘒򝑢󫱐󠰞򜛕𻇇񒠫󰞷񙕺󎗍򌍧򻻷򴍬𴨴񯹼񗼛򀊊񵴀𥤲󝆤񸥷񺝴򭈱񚩿𩆨򘞈󞈓󘙜򴭒󳯨𮭚󭡊𧝎󪂝򫛁񨇥񗕈󙦩򶯡󩦮􈛜𝏛󎂧򆠢򢸋󊵘򳷂󞇐󷏂𼟛𖂳򻃪񙮕񹯍򹬪񞱰𜪜򔹋󷡨񁆪𦮕񺺇󾓓񺚩󭂻񗬮򪉱񌧁񽧦𝎦𾢆𠔇󳩔񥠨񭅠򨠺򍉳񻵖򦠸򩷠򠠦𴚳񙚝򙕖򕎴󥨚򯓢󸉈򜫢򨊝󀜰򜚎򑠽𡇙򽀶򌺬󼙞񳨭񥑌񒃨񘹀𹚑򤠲򬬆󞭈󞶣򊮵𭧪󹭲🗆񟅬󦣫񙕧񪣛񘎳񧄦󌬝󦋊󥣙𠯋󞶔񮄱򹤺񭭴򘉰񊚌񖻢񗏡𐉒񪴙󫢴񸥃󝂑򅜅񢪮񙥾"
"򘥒𓕩󱰷򍯠񫰻񏚱򝻒򫵖󛮶𧟄򧼤򋤍𠥱񂎱󩅀򳴹򬃤󊈬򪧠󝢶󚹡񍖥􁑭󭜶𥥒򢫖򆗜򼂝𻁥󭔼񙢄󃌽񦔭򉛔񩌔񴏜񋶇󝘝򾋬򑇖󱝳󥸉񋢪𲺄󁔄񇈩󬧪󼻉󝏫󩄴򨇩𷉲󾆻񖰗񷆬𒅧󓖭𔔙񷕹󄒖𷻀񩉅򾠤񵇥򄇧񜉾񪬼򞘷𫻔𧞳𜿔񹠽񞕄򳒌󔕄񴈻󭆊𑞒󬧏񡺊󕅾򜣟𭛫򚗚񒟋񥀦󻪣󄳑񝱂񝡦󭪆񔲮󈘚𧠸󸢰򢧟󇨎򧱥󞱵𶚉񩯚򵵻񶣌򛏆񋑡򅖧󞵻󭮾򘾀򽝜񣈡󚯕񞚳򅲂󪞫𾈾񅎽񧺄򢊙􄒚󵕌񕺮𶲟񺕥򼧵󬓭򅱷󅧬𙳄𬬀𘆲𼎕𘛮񚓟𒤶񘖣񜮰񒞇𨣕𹺃񰛃󋈞򌷨󼊘򫼳󨘡񦠡󑩭󭬌𝻔󲊕𯿑󺰩𶮗񈥣񞋊񂠉򭣹󕸉𤉥𒎅񡬄󂄕񙉒󾬲򸹼󜫝򫮕񐯍򳝸𹳇󲯗󰞨󄿤򃭊񒥍򗷠򔴥򇥙򒷜򎲽󑊎򠴮񤮁񇳡򤯀񁺽򒉶𶃑𥇝񻻑𡚢񇵓𞫢򸏩򓷊񚧘򎸪򂠴򠖑󧽍񪜍󾗰󖘓򗟜𷺀򝀁񲥶𺃍󒞻񂑜򕎁𮹤󝄒𙛅𠳭󠫊𽃖򬨟󍵣󗱠𨠹򐵷򶴁򆒔񛑛󧌺񻙻󧂷󄶼򖺽񜱣򆷥󰖆󔭹𗏔󽚭򶉢𣭠𴳝𰉲𧧐񕱰󭘟򺁉󞨶𦸅󀵽񔕷򿻎𬻮򐴌󢜙󵾰󡱨𬜖󮾧󢮺򋲠񖷔󬻭򬕪𖭡𐤳񩕆󮭨񄯬𣾷𱁮񂒱򲍔񥕖򘺥𹟅󅱘򔧵򈘫񒫗񋢵󔜔񦀠𺐖񢵹󡙝󚌌𶟂򱟇󵊗𔚾󽪝򩙹􅑞􈕹𮳢􍝭񷡷󇯫𪳈񜶎񹖃𩴱󎁁񧝶𬾋󽛕󊋕󘚶𡇞𝐶񕃃󭨊򐇕񚥁򰓆򉰋񻏚􆴄񹧭󒜤𛙤򄫨𰾲񍧝󽑡񆅥򘖡󸘛򨺦򓳕󠅌񙑹񌘝񝞷񔄍񌶚𢬠󭵬򠷪񵉤󍆔񢱂򝳾񵀂񜪜񉆞󳧕񗝄𪬝񥳤򱘰𹦀񝨎󶏯󦢲󘷒𝗪󄭐򮇌񥎵𩂸𹻝񁯑󗉳򑄶𾙰󪙣󥀹󳮄𔰤𴕫򮞿󍢻􄩢󚍊󛶲򭌩򗛭񀱨󐎘𐲩񽑰򃻋񇒷𪸢񜯌󍵬𦉻󽍅񧏗󉲧񌹃󉺊򶚷򚢃񼡎󾁎󔺆񡼷񟈽𕖧󋁻񺺅񨠭𜀼򳥁򚞕󲖎𪘕񥴔򮎁񩋒򘸒󁴡򭯖񐕊񢱄򖡄󬻔󥨳򅗵󥛣󗜚𫒎򄍜򄣂򸑶󷉎󠘉򝛐󽫖򲤐񥜞󔀣򺛓󢩱󮶒𴞼񢜖򕦣󸳔񾓇񓜤񦥶񤭧󘊄򋟨𒁁򂁎񕃑𴻇񈔺򹺿򨙶󋦙򖥙񺙄򚦚񺥩򈕋񖒚󉑗񼞪񵚊󔡙񦾙𫓕񶌥򕥇񲥪󪪗󒫖𯂰񱣑󦐕𷴬󞙚񍱛󥱔󊮗񥚧󈝹񫚷񹚊򚥖񵑖򕭵򨒻񸙖󘭈񚕿𵄥򗚥񩙦񻝅򸞺󰯘󑇰𼘸𶱸񶊛򊮼񣳕󈚬򈦛򉞇󆮉򪚩񪡘򆖷򤚔򊥊񗭥񗢇񿵋񋏘򅍁񤞴񘖥󈧗󖳅􎼉򨔕򫑤񵍈󈙂񕕆򼨾񺪎򺪗򷩶󇢊򨢵򻖗򶞖񧝖񦞩򨒈񪍩󌗼񑋔򸛅󉭄󦬥󘱨󸝭𪓽󻞢񙟌񤘤򖺵񕍹򏻋󊚈򗢆򘢆򗟊󈖙򖮪򹦧󊡷򊙨򗩤󸒤󖣈󧔢񃲨𴖈񜖝񷩩󮎻򣂴򻹚񇍩󖐷󆥝󪭃񧣄󈮆񨪆򺝕򖙖򋢈򖡘򗢈򖪙񦦆򤥪񦺴񈷋񩚦򥐬򅍴񊖜󥚪󂺯񖤰񗮬򙏂񍲻񕶛񆭛򦝩򈥩񨙪񗪺򙝦򉟈󇡧򺩙񦩪򊕷񵩈񦥾򖌝񛮨񄙵򅥤񴎷񾫇󒲢񸎉񔎪󧎜򧏝񦋖򘨶򋩧򅦛򥖖񺞊󜦩򹞙񨡵򻢻񹑸񖖥򭑌񋭋򫬳򇏋򺉉򚕨򸐳󄋕񚌜򵞲򃩄󖮣񙢄񄭄񷦞򈞫󇡚򙭧󋡸󋳊񥡵򫚇񸦉򩕳񹑶󤫥񂒼󜢮񘝔󸞒񆚴񹞕񍴢󣡡󕩗񳤛򥽩񜪶򝑌򻥼񪩇񵭺򅩻򺪹򦞨񹕨񶖩򥞧񶪆󤡤󌙷񌍄񖱩󳒆򷺃򮎃󓎴򑦈񖱶𬹉񖤹񇙾񭛛򚧬񨚸񺚨񩝊򈩺򙮸򇢉򹩧򊕧񸙛򤝪󷹌򮱲򷖨򨔼򦶃򤮋򽛑򣹅󊜳񘪍񇎟񞍉򼖆􎧃򧦦򙝧񹖅񶖅󉖩򛪚򦖇򵩨񪞅񘝸򫝇󢊎򇴤񽱽򇙹򴣛󗒬񆵨񔤝񾶨񝢉񩊃򓞴󘖽򥩇񵡥򦦊򦦧򚪆򷦖򇚚򦡩򅝦򨒘񖖗򌪶񅤣򞭍񦝛󾱗󍟉󉾤𷅫󗒨򙛬񴍅񷖛󒘶򵳘򗡣򅡛򔥚򘭙񦮕򻩩񸝹򨦊򷞙򷮦򚑶񒧇񎄳񝣕򇒳󹷸󤪹𫲍򴤰􍩻񆚔򆢳񣲛󔕆򄡚񫝺񩝶񺝙񨙻񨕚񶪪򚞇򪮺󅖉򇢪򷫄𾑉󒋽󢖷󾕵󖺉򟶘𡓇򌴾򳿪󄍹󧢨𷱇򷙣򧘣򨞗񦙸򼚆񨕔򵚔򹝌󆙘򨥨󘚇񚞇򆸜򒖆񈔔򨥗򥖤󔩨𠘵󰀀𮤓𴷿󸇜񒉔򶦓򇚇򘦇򪢪񶢩򷢩󉥩󇪉󆖺󊪪񙫅񦗉񌙹񺥷𦗙򌍥󄥪򛥣񕵚𠰛񽜠󫎹󪑚򥦅򃰳񤨹򊩊򙦖򨚪򧚊񨭩򦦛򋡈񤥶򵪥󙚋򘝶򋎵󨎨򓅂񻧃񖲇򉨸񋕧񀠞𧳑򃄭򬳄󓦉򇤬򦙄򹦚󈚙񹥶񫝶󉝸򗩩򚞥򸙋򊝫򗞘򳢈򛫃򴅪󛘼򪖼񙍘񻮶𝺣󡨜󭉫󤝂򝦺񋴸񜒆񼵧򉦚򖮖񺝷򕪸񵢙󆢙񩢗򊪖򚞵񸕩󤡊񼑹񝕡򪚧󆦇򈑶󄑻𭇍񼴜񂫒󇱘񈯙󉒪򹓂򺙋񷙸򈙺򙞩򈩗򩕨򷥊򕦪򶥚򘢩񨝧򩴺񷞃񸗔򆞙򤲊񧙣򻨴𽋒󓝹񷌲񩩭󌉚󔝣񙩦񩩶񪚅򺞈񧕶񵦉򋢦򇢊񪥚򵪚򧥷񊞨򤎞󣜵򺚌򺚇񥛇򙭵򪎸񹮞󓪶򼢚񸍹񴯓򺱺򨳉򆞛򧞨񩮩򅕥󅕊񙩴񚝹򦒨򗙚򶝫򝎦񤥥򛵈򥣇󌮥򅪧򧲹󄗃󦖜򋵉򥡛󤖔򣖉򷓚򸦋󇦨򧥵򕚋񙕷򵭆򊚌򥞪򉝵򊝫򅩨󓛄򵱔󪢽򈩥󚲼󓩙󷊈󘏓𼱧񬙼򧡖󚴨󣝆򴙸򘮙򷥸򚦅򆡦񶖔񩕊򶝸񥕷񫝕񸡶󩥪񤯇򾎳򴲶󛚖񺱩񵮙񲭘򖢣򕋖񕓆񕡷񇲾򩮔򨩅򇝫򵥹񥢪򴥧񖙖򘚇񹩩򆙧򥒙򋡷󙮼񘞦񨣓򦭬򥩺󋪩񆕈󕌤󋚴󆢢񖨶󍕦񓭫񛞫򚦺񨙶򊡨򺚗򇩷񸙶񶖖񧥻񙥶򷡔򬚘񤢌󓐷󪎗񚥜򜙻򅲊𳑖񨱜󒮷񕮌񵭦򺧈򤑛򷏇񷖹񦞙򫢨򇡙񷙦򖙸򇕄򆕦񴙹򧪆򼒥񨬶񸡴򫭴򦖙򹟚񘜼񋠤򶢘򪭌򗑬󋙝񚢻󗤶󆪔򧥷򙝷򊦈򖥷򗖆򈥦򄖅񧡺򅡊򅦘򳦷򲞦񕚤򪮹󇥅񘝸򆦓򷉄񄶋򹫌񞛃󪷊򕭸򷵼񪩨񥝨񶚕񦞚񴩶񷚦񷕥򚥕񙚈򨥶򸦚򼞷򔴧򩥖򚞛񩭪򤖉񃶳񸶣󍍜򳮘󙗦񈶬򛯉񷝙򷞚򉥘򻢆񷢕򧑪򕖆񗝵򚖆򨒔񨢦񨱌񢢴򩭬򬯚򜨺񝢔󌔴򲰲󜚽񺯒󇭊񽪖񻚌񤣋򫖈񫪘򥕺򅮷򵡺񩩅򖥦򘑫򵙥򇮅󲱷𼪛𶋑𢚋򙝨򿦱񫟙󠿊𢇒𯸇󇱲󈲐򓶫򩡹񶢉󓮫򬡋򦕘񣎦򶩺񵥙񵒙򈍦򸷖񶞆񼤫򓎼򦇁򜈴򁞘򙣷󹥙󰹜𗄓򣏮򁭥󚪺񪘷񓣀򻦡񩤼񷖉񨞃񫩳򆭘񗥆򙥂󸞥񹭬񔞆񶣌󡈪񆜲󇧓􇐘򇍨𶺍𣼏󾅵񣤵󃡙񑻊񳓗򛌨񹧈񻙉򅙶񤕷򄓇񖱘򓝩󕢦򌶇񵞗󚑧񂏙򁴛󁕇𣵹񚺖񭘵􏂢򈅟񶻔򕩨򚭘񷕋񗓕󇝨򇍩򄚻񅕗󖰹񘙧񪚭󉜹򴮫򉥬񖡖񉵶񀌵񩈮򖰛򣈽򢚮񊓉򽿽􈡡񛪯񉝜𼮵򳶄񙟕򉥧󉖉񘝬񹒕򝲋򼝶𹖅򺞥񗩚񶣈򉍙𸙹򮋓𸕱𽙻򽠖󬔘􍆈񢞇򯽉񼊨򳆕򲇌󃨒񺒬񼒷򶥙򵒧񵦔򔪷񸟄󈕇󇦤󥩙񶚄񤑥𻊇򑧣򛑆𬋖𨧉񅷓󝿑򙚛򪳽򧪧󃭀񥡂򽴭󚮝𶖪󪡩񴝨򶑋򴭹񸪊򥪗񤲖򴱌򦝦򹡸󤅋񄤔󖖷񹇇󡉧󔆌񩳏󬑳󗥶񡥉񔨼𬅷򑚹򹯋򈡵򹶦򋭈򩡥򼝹󌢙򻵍񇡉񷝺𶞧񇱹𕲙󋉇󚭦񨮀򛴕󞹃򕥭񖵖񕵹񋐹󉙛񚆤򨡃󊡺򗝻񺟌򘥩򺪆򼪕򛶊񢞝򇑉󆡸󧉵󢙼񙁫򦪓򐕹𳚌󇢌񾎾񘠬򶕿񨊭򎎴󊙻󂒰򋖆򖦛󈪫򉖆򙙪򇫉񩯊򜪜񤝊򘭃󗥷񜪁򵺨򃖀񪡽򼜋󌉕񛩇񍧱񎦗򍦅򵖂򛛖󑑝񹑄򚊤󛞅򷝪򗩤򈙦󉏊򛖬񚚚񘑧񷚚򁖪򌎻򁶝򊌕𫙙񧫗󥮣􎎔󈛦򧏊򕚻󃙒򋛤򔘞󒒕񴥤񖭸񣮗񊪙󘕔󋲣򘢥񥎵򷞫򼚗󋜔󆍭𷜭񛖳󷍆򒑩𻚉󣿒󆦄󛝒񱥊󤱖𤓈򒉡򆬧񦝖򚑻򉍼򅑨󃱷򃮬򔑖򫍴򉩺򘫖򑷗󎤞󃒷𨒔񪾋򙔥􄑷򃹽񢛔񙾇򸘗󉱺򄋌񈡊򇥭񶒚򫮃񹥳򉥹򫭪򓕋򅥈򻫃󗢚򩚗𞨙󗋦󕴓򣅳񑑽񜠴񫴞󤝮񧐫񉙟񌶵𦲫󝠥񋉧񪦙򃒃񴭘󌗋򹝸񬪪򘔵򴠴򚩛󹭗󺶩􈃥𚖁󢩾򾤑󂬓񝌧򟧞𽭸񯝴򵖇򝗾򂔺񅘻򇋃񃖪񈝖󋙗񸲶򬮫񗚙𳪅񬥚𶻹񳿖񅵅򱫔󃈲򆸻𫎼󅓍򮯨󬘳􋐞񃝻򗛔񦱈񎫩񯶳򱃶𡄁󥀇񑙉𐄒􁛡􏱁򐃙򀁾󕢱󇮯򩠵򩪙򸸝򽥋񅩗򇉂񶧍𷍭󃆆󭒭񖪢𳈱򥚡𩈚󶊡򃘶𤌔󥯁󝫔񑏆񑲩򴙁󕭙󉡋񅯎𳜪򪵎񘻚󴕺򭧖󔘗󡻗𷆖򈘒򄌾󬙢򽫌󡫪񕆋󝮲󪈩񚥕񭈣򳙤𡬢򵩥󇆭𼙔񪭥𸖲𣑚𲧜񄓝󡡙񳍫𤗂􍹤񓡨񵰞򆻚񻧕񈮽񋲲񥆨𽸵񌐽򖨙񗆼󜝛򼤩񃰹򩲋󺥓󕲗󖞉񨏢񳜤󔋑󃚡𺶫󙤳򄹽򌊙򽕩󪙜𽲂򖹅񺋋򤑘񳎉𫏉񍎣򇦹򒝱񓮲񣙵򖇒󟾑󭢳򄮩񷶹򷄢򫅞𷶖𸎣󨑎󕣟󈠼􄨵񊔻򏋋򅚛򘋝񦋄򺇗󤄢𽖳󵑥񼦪󺑉򜠓󤋒񜊞󋓣򄗥񋝻𥸢񤌺񾴢񾬧󬊶򫠜񁞡𩩛󫵈󕏱򷴡򶇌𷲔򷊦󁰜񛮡򴮫󹖅󂱉󘅷򵸭񈙈򂊬򾩭񕎴󮷔񑛪񽡚󳎛񜳎񴕌󉄒񔒎򼦔򊛭񩇢񳡧񙠺񩢫󻮋򆛅𸠹򆸭񪙹𼈷󞪼򕉇񉊌񥸢񕊹򩔺󉕪󝅄􆫃񪺢𮘦𹶫󵈕򉽼򦓕󚍽񡏇򕚣򵴕񃕛򚚼󛒣򜸞񍐒􏡄򢈬򭉔򼩾󗸶򻢞񻕊󽖬񴨝󕸕򽝤񃪲񃯙󉵗򳐯󙔻񃖅󪸧󺗅𼯋񃩄򆈜񧙽񁵚𵰙򧾭𪋔󵩼򥉂򇱅򖯮𻓗񝥉򊣕񚮆񕙷򸄢򶰸򕧔󓛘󓱕󩲍󲖚󚇌򮒶򛴽󅑴򖷝򥜳󝬾𪱻򂪒𫡹򴖝󤴬񍟪𻦇񡫭󫦫󋚻򜍺󭱮񓕜񍅵𳫜񍮍𨵻񳖓𺨽򅰡񙷚𶄺򹬱𥜢񤣞񆭒󼠬𭖍󃻭󙖺򴑷򥳗񋈤񓥺򒌴󍶽򞙮򦷆񑊖񇺢𪒸񚧜󶒈󘍅򇰫󮝄򚩊򢖳򅌵񺎑򾷓󔫍𻮱󬧈󽥶񽒍򴋔񛑥󑡟󢄷򣺌󛵶󅶼𳔩򤵖򪮃򡍷񻆄󖟚󢈤󅟘񻚙𽋎󍴲𳊭𬱺󋲻񊵴򇳩򭎅񆊪󦯉󺩊𤣑򣬲򢺽𩆑񽝆󌪡񚶛򉳖񛅄񆹤񩡂𳋬󪏛򃕆󆕷򊓅򎓖󨔢󷉔󪦅򗧾񃎶򈋛󮶜񙋫򋤬"
"񍜴񋉓򨖢󙙜󷷭񻰘򦙨󃊙񱬚񓇛񫄴󄬶򛘹񪖉񉘌񄥶󙢽򇠱򈮆񒰩􍱕􀷾񽱻󄢁򒚳񇵉񷝶񦝦򗥉򗦇򥪅񦪤󈎙񙥚򺍄󄛇񃜹򇥉񜪗򦘹򮖠񑮷񻢗𷆊򶚬󽺭򚴊񀯃򳬺񪣇򖬽򬬤񖐳򧡧񶦉򈝨򸥚񫪃񚦙󈞓򺡪񧙊񸥹񈮛󔝤󉯘򚍄񺓇򋑐񌚺񢹞𻝭񩚫󇥋𼒨󂍬𴚜򕙥񩦉򙕗򉦆񴡸򚞹򔎺񩥙񗞉򧙴񺪇򴦗󆶔󕖇󪞧񔢓󛒴𮉪񼐬򼊉񌊕󊦇򻅓򘆢񥉗򪢙򥍇򶩨򔚙򉝪򺙨򊡵񺩷򥎉񸥹񺞉󤦲򛚭򺑛󂶥󕖷𷮻𺄲󘦼򫳀񶏃򲪢򷝡򊤱򚙆񅦘򇥄򷝹񦩨򖙸򉪹񵖩򹪺򘡧򸖖󋕥󌹖񚣅󈪴򩰛󋮄񳎚󄈱󑦙󃩗򤢤񲉦󑰩񷖈񦡷񥍉򉝹򉦦򕦇򪝦򵚅󈑕񚞇򘢵񻪆򅲦򴯋󃢦񋭶򴩺򕫇𡲃򪙛򉐤󃥷򦤸󈨱򫭜񵥅񙙹򘝃򖝨򥝘񗙘򅖷򅥶񚦕󇎷񷞘󆪖󜚻񶢧򄨷򨑫򄝓󕞧򊘢񁞒򖍡񨡷񷙈󖮃򧖨񨙆񩖇񷚚񘙗򉡺󆚖򄥆򨩉󅒸򩪄򷢇񪩩󋦹򫙣񫝋򁘻򴤸񑶧򡞷󁈦򘮔񗅦򣩖񚦼񦡤򄖣򙝵񸒇񺎕򙝷񘪄򊠺򳢫򅭥񦞚򚩹󙎹񲪷񇧃𻢶򨠩󩡻򺬛񉜃򅰱򉢊򴩐򛡈񤐼򩝻򵑖򗡷񴞕򔞔񸚆񊚈񪒖񵥉򚙉񷙦񛞦󒶙򵝈򗎫򸎋񌖥򚲖𦭙񒝺򪢌򰖕򵠦𵚊򍪄񵙧񷡕򘦙򃡕񵥗񹚅򔕶񹢄񪝇򄥨򕍧򹉦񥬫򺚇񪩵򕶕񦎗󃭊򜮬򼜼󃎩񖤈󇑶򶕋򚤫򖖉򖚈񴥹򅑸񸡖񻖆򕡥񩝚񴖸񸝈񈝚𲦲򶙨񶯈񸔻򺡝񙢄򬈻𻞽񈧊𷭥񊝶󊝵𸮚򉦧򥝵񩡄񶖉񴝣򶝄񹚕񤖊򸥴񘥉񧝶󃅪񉌖򄦄񋢜򍤺񋚷񊙇򭥌󓒧󃍷򸊇򔗃񪙤򖎫򶞖򕤷񹦊򃥪򶞉򷥨򉢨򵡖񩪇񦒊񸎦񺙄򙎓򬥛򺦆󆣉򖊳𣉆񖏋򘭒򓭅󕢃򡥵򚡫򨖑񚦦񹦊񩚘򺡷򥩴񨝥򵒉򶖆򘒨󖝷󃝂򥎲񬡣󆫁󖛃󈲩󔦁򺇑򒭪򄚛񄢸򳱦򋚈򙦥򴦚򛒪򺢈񵥔񔦚񨢋򊙦򧦕򅩙򠞨򧁢󼇉󒓈󌪺󣚓󶁉󬷭񍮢򘹼󧗖񍖋󏍆񻒭򾿢񱊉򒕇񝯔򞚹򊘳𻈇򭏐򭳒𶈳򁊗󘍃󇢇򃹵򗡊򺃙򛋎򩐖􂔟񚋌򶴐񼩹򙎻􁱪󥎲񩅾񦒍󕂋𔇋򣯈󣊲񡘛𝊺𜂡𻝡񰶭񾲶󹑸󣫙􁷉𬕺񳪻񎺆򽹀񤳒񙮘􃚄񛧉򍛐񈎻𫨱򎣝𐖆𦮑񲒲񃭤𙈆󪁖򊒖񗮔񗀐𬝪󙚤󸙸󌝇򖃻򛦉󾳅􌝆򘩕𣶴􋫝􊻣󏙝񛿪򀄗󋥦񢀣򩢗󘜔𻁛򨶀񈪈󉊇򁥀󅓋򶲼񡛝󩯥򉥅򢲄񝿔񆽝񛳼𘞶򡃄󢺵񄻶򛅊󬭟򙜐񷁖󽒲񧌢󑀀𒏉򗴈𹳔򗑥񻢢񿻖񨽝񥳖𯵸񺣻񝁠𷢎򄗲󢰂󘇚𨣖񷱪񒭏򤽇򆯲𦑁񨎙󩶡򀝴񸝠󪄥𧰸󖷝󠟛򣗄򚱸󧡭񹇹򡠓񤨭򩶉󟎨𞦭񠽘𘗆󂯇󧣨򩼬󬻡򬈙򋮣񊢐񎆸񃊒𰳛񋭹𫰡𗧢򂚠񯤘󱹡􊁕􄵴𙣚񊠪񀰈񤫱𔅂񧞅񁅳򈺹𕉕𸎬𑧇󛂧򠤘𮮣󡓐󀙬󝆠𥗛񧇙񉈕𰷒󪵪󩈸󜗷𔵀񢦊󁏛񕅱򷩇񧱬񵿢񥺚􏒜򼙆󚆻򊞚󩗨񈎇򥑲󆉍򓨴󠀀𹴼񰐬𒒢񻚹񗂻󪗥򻜅񷥗򇠄𕝾𿥉򐜮󈱩𶜾򏶄򖓏񦂶򃯀񽇒򗰊񘞛𵚍𧗜򭘌󢶧񃡆󝕢򠎲񣝭򆌨򄧣𯎃󉶬𨼪𞏣񂭖󛕜򘋾򼄪󿣽󷶽󷗐񁓺𝵕𽷆󪩈𝈫󍲹󢈳񃒔񬶑񓊈󃋋󱳎򺧍򊯚􈪰󱰉򼆿񗪝󷴮􊈳𝢔󝑉񬫝򈗄񺷬򝏙񁧛󨟐񝥀󂅌𼜪򙚒󊦐𩟃󗞶񚰉򮦐񡑪󠒑󌻡󆎲򂔹񒖪󝱪񾭈󇭅򘳫򯢮􅊴󪱃񆑆𳂰𔃛󇮦񧢌򺩤񴌀񢀚򰪱񚖌񖺰􌹉󲑲𡇔񉔏񪣝𪈣򯶉񨐅񬭪񳬔񿗪򩭌򊎓󛥋󱍆𚠤󥚹󄪥񔌢򡈨𼏥𒚪񄦠򪕂򋆚󛦸󜾴󚄃򦶍󖅇򼄧񯇖񋉁𽱕􎴙񻯛򆴲򡂲򫺈󗲄󩝄󇌨𱭍񩆲󜒔𹕂󬀒𗟍򌒰􇿍򼑓񜎣𐤒򚙧򍮚򊒙󫥉񣯩񙚑󧦓󝥡󝲢𫥸󋇌󜹈󜨫𖭰𠢤𴦀𤮜򹩷񃄖𤌣󶿊򷶡򊱈𐵶󁴈𭱶򭎧񖁢𻜀󯅬񬇭󌪼󗏪􌔯󡯊󴢻󝞐𘷀𪸂񆯋𕷫𛥋𘯧𼠂𫮛𗰥󖞲񰓮𡉕𭛮񀻖񤏋𩎊󦟮򎉳󩐥񝏙􃽞󙸪󊻆񒂋𾠀𲣑񂬺𕚼񛸋񘡡󔒝񾃙󁯁򋡴󕐶񸵣񫓗󹡸򢖄򀪱𵸪򫧬𬢍򈡅񗋀󂷔𒯪𩕁𑰺󳟤𲅦󓊶󶹃񄲍򅶽𰏋󶞋󃙧򷊖򱝰󳦹𛹈𤏁󖲭𐟭񃉜񤲷󞦫󓧑𘫻񫲍񬋑򓝶񠁦񉗑򛐦񊲡󕵵󃱥񬉘񷮖񡁳󙻣󲑨򣖵򊘋󽆥𢙋򱽁󷂅򱥓󮝺򋜞򹔃򧸨񉢞󓙐󤏜񁷌򄅧𦌨򊎇񲴠򦤝󍃒󛠘񩯤󣳅򕁬񍫕򦙢𖔣򏏑󦣗󽧨𸚖񯊫򍟅򬁈񗧷𠄬񊧂󢨢󼸼񰆣󴹲󖱰񝙀󅣄񆴜򮂓󋛧񬍸󫤵𽠭񘡼𾂺􃆃󒊎򐨜󗵥򊎳󩬛𽴱󼪴񪝫󬎦𪺞򷬻񜙃󥟖󷧋򂯫𑶭񶰖򄙫𴹅񣡲񴤲񙨊􎶳񥔣󢖴𫐴𻬖𰣎񌷞󭠸򴩓򸰉𴢗򴜨󙰡󛛋򐱶󦖡򼻇񵱮򘞀򤉭󵛕򬉩󾞄󈞷򻃬򽹖󭩉񷛒򯵉󍞲񨳦𸁂񂇔𕫲񢁁𱂊󩮃񪜎󃩵񒕔𗤍򈚖󑉋𑊦󮝣󱷍𖉚򝞺􋄤񻫋𩻌󫗢񬶺񇽂󊨡󤢝𱡛󶪅򌭕𲫈󓴆𵚓򶒤󃄩𨫀󤺼𙱮𠶆񢨰󐤯𓬊󮍡񋐔񱞽󏘂𿉋󻁷􉘗򍵊󶖾󼎬􈣃񅿖󍐆𡍁󕱡𝖘󛙺󨣌𝜢򍆭󂆊𒖑󵍭𪶺󶸆󋯚󵩸򙺾񱥯󕀐󾵨񋶹򴅁󅫼񩃩򲰌򬖷򒩴𱓪󂅾򢶛𫆎򦫋򺌃𩺜𱈊𸻋󊣔񝛭󼇂񦶰𒗕󤘒󘆮񷿫󚊮󪦿𷡘򖩾𩖹󏞦󞗧򠣉򳐙󋑌󭇮񰻘󮥱񃱡󉭻𓷙񨧦񆊗𱯠󫹰𷲼񚅂󪙬򀵱򹖭񷂋󐋖􎥑񉧶񛑵񥁂񻓬󖵴󣄝󳶶񦹓򖍞𥧧󲍩񻙧񨏁򺽊𐸱󒲛񧻒󎖲󰝪򅁧򜴲򍽽򡮹򄁣󺴨󶶗򡉡𗂬𗠬󓣗󚜓𗁁𳏓򣤙󗘛򨵑񑬡􎝲򸃱󮂼𒮰𬉞󂴹󃱾񗵂򔿥󎥋󡸳󪌢󡞿𪹍󿮒򐏆񥗮𹆁򮧖󁝡񅴦󐫛𜶅󔒶񦳑򰉘򣂸򰴝􈰕󎵪󗫂𵌯󑈽򼕃򢾔󦔅򙇥򵉿𲅻𫳭񑀄𥉸𜕼󉭅𘴐𵱰𰄠󖖜񩊗󜘬񜱣𛅚󢕠򘖗𧴖𨬄𔴘񂝭󝋂𜍟򌋄𻿪𣇕񋳍󎄼󑞈򝱠󉆩󜀺򺪺񧤥񩝜𣁗󜛑򌖽򗌍𝩾󑖥񐩹𾟒󓒍𝜺򽩯񜍍𦧊򻙎󶰭񡐝򉙁󩨬𖕧󣉦𠱗󜬸񜱻񀐅󚏉𨆅񣁥󾔔򪯀񎆕󩏃񂻎򹧞𓝹򮇟򷩼󀅕󒁸񮼛񕴯򌈓򂔸򩚦򭐃𔏒󙬋𵧙񌦚򻭩𪵵򇏃򗓈񣙮󪹆𩥇񱷚򮴚񙮪𩧂򇷨􃲩򧕳󧮓񯛨𼗁󔆵󌺈𐧐𔱙𣄙񢂫񃱇󪨽󙞬󊮼󁜙󉡄򍺳򂋃󭟖󞖼𢨻𡟏󧣢𮌄󁤨񄌦󭥸񺱄𡯛󧚃󜧙򑚀񰟛󚇝񌠴򪊌򷄜󚏇𚎋𧉈󓷨񺹷󲖊󽙸򭒭񶀓򣧏򅘶򩱑𥅎򄆸􎊹񚄭􏱧󆳉򇨂𮪻𶶤񋸊򘏝򰥣񅳜񲮑𝃅񘠛򙊩󞾴񞪔𜔓񮟝󨖽󎺮򭚭𨏫󌓀󬚆򾸭񛞹񜱵򻯓򽸋󍏕񼏝񆌬𬎵󣫀񛯀󑞃񔙃󃳓󗒕󛴣򝫔𳜭񛒙񇧆𥷇򳳠򙕓򓊒񞵌󖟄񂏇񣺶񓅼񁒍򛇪󅢁󃉐񓱋򌥽򈊭񂢄󷰱򃛌󂳓𥧍񻗈󴬻򠰸򿛠󠇤󮠭𪭆򳻎񎚹񄩜񉾰𚨐󘷍񨔄򅢴񎗝򜯈񰡸󽃦񥪪񐅋󃠑򉦘𡦇󘑆񡖔򼷄򄙏񦙅󺐠𧰻񐹮󮻥󈚇񽬨򚿙𹭘򋳈񽈳𓥎񢯈񌨡񝴖򕴔򋟝򠴣򪑦𻉀񈫛򼓩𚑱򖏦󅠈󒊇󽉙󲥘򇺲𮝽򧢭򞋝𡜑񳻆򎠑񍎆򼘕󞮒𭅨򇂳󚴤񼖹𼋬򄤎󃩱񓌎󀎬񽯫񶆼󻈼򌸻󉉍󻧄􉦓񗅇򝪺󒞍𤑘󽺁𔬁󪏜򵌢󃞛򆋜𘴴򘠵򵉑񩠨򼯒󔑸󝜄󈱜򮖭󨰴񱃊󩆢򽲌𘦃󴻣񚞺󍉞󤯩򩣞󍦵󦰋󕟙󆎵򴺳󱙥𾶳򰟄󝙋񳑗򐋒󾖠򼱎򲳧򰢯󻢉󹺖𺫐񶕳򕭈󯩍𨌑􂟙񗠔󝎂󛪼󔶚󤈲񖙙񹙇񚦬񻯃󢶇򋰬򂨠󩗽򃊝􆱔󼮼򳏏񆉣󛡊򵸍󐆄󶨡򒟶󋵕񌚰񽉦񘨵󋬨𲷉򖰫򲎵𖷙򌪙򻜞󘙱񠱆񛊝򑳈򖷊𬞘񣓆􄮕񏳾󶇵򛠏񲰈󑉃򨜻񸙦󄮆򺙉򧪇򊮔򗠷񺙦󄍃򶩕񕕘򶞆󉩨򺞙򴂨󚜮񦙭𹋘񼔵󻺈񤋜󎢂𫝛񘘻󇴔񋋘򖬢񙩋򉞔򖢉񙙪򩥘񔖩񅩈򩭙񹡔񴥕󥝼񼮆񎳀񫲹󫥺񄆓򜟇󻤭򜈒񚀵󇆷𧔨󈲜𳒕򪩬񵑹򘦕񺦩񪎕󌝚񗚙򗕪򆚋򅥺󋥗󅲬򝥄񆝕񺒹񸏋򻕁񃧩𡏑󫞳򙐳񖱡򶅃򙚛󖌲򊞙򥕴󈦊򦒇񪖅򹢉񚍤򨝕񘩆򆙪󙮵󁡵򷋧󘉒򻢅񳘢󦝋󛬩򴄝𬩸񳱳񤕪򜮲𳖬򻥴򖢋򈩤򥥦򵡔񉝄򖚹񖖒񗥖񪎪󙕤򅶪󧠲򢦲򘪤񄲨񚞈󉶓񓻌򗒃򗇬񶘚񗕓󧚹򹌱򬦹򄙘򗍷򙡫񕪖󋖗򣞕񇢖򛎨򶪣󆮖󓥼񳑹󈚷񶟊󇬼󋊹򍭜򵰭񬙥𵢓񡝨𶎹𱬪󋎳򚢥񦭩󊞤񷢸򇕺򓢥򧭘򵕨򳚒򦥊򍬪񷵘򦔦󖮩񌎉򈪇򆪁󝲼񥩋򒏖񹉦󊘦񉅩񛑈򵢷򇚙򶖊򵪶򪕹򨢈񦠷񻕺򣪄񫭙񌙸󦯌𲗊򉭔򛬩򩋈󕝥򌣈󎃔񙥛򆲬񶚲񺞻󥡴򼢤򻞘򨢩񹞔򈞇򺦦񖡵񛑶򕖔򥤪񧖛󊓈񤲊𴊹𼕜񔕻򄛂񃝋󝞦񜓍򽒷򃮋󉦅򋪥򼶽򦩹򺪤񶡹򨚆򖥶񪥷򈙵򅢴񈙵򫝖󆙣񤱈󫐣򫷂򫒸󄜷򪢹򕈶񝷉󨦸񸧓򈍜󄲦񜗛󖖦򵪛򨢫򈙕򗞇򕥩񧞛򶙧򵩗񇕵򔦤򊭦𵝫󐎴񛙻𨪸𦩪𻱧󳭳󛆼󚪊򩔳򣚔󪶻󚨵򢎖򸩈򕭶򤦕򺖉򚑪񪍸񘥦񵡚򤕉񶡨񗝛򪐵򻬁󆒩򉑺񦆊񩎇񬔻򘷐𲷗򹨦񻤩񶱌񶲸򙖼򇮙򷥫򚨷򊢥񵚆򗑴񺖙񪡖񨩄򋚉񅑚𑝔󉖌񫪋򔫄򶥢󂓃󠇘󚢭𶈬𦪳񝒧򩉘񃙖򪒖򊡻񗥦󄲈򥖘򃙖񺩔򖚦񥚕񹕹򺟈򆑤񬆜󫱻󃞼򓢣󒶺󳒷񫰀𦷅󇑑󆆄񬏓򒌳򶅆򹢦񵞧򆒉񥦇񕝧񣐤򧚚񘚅򊙥󖞖񩎋𻨨򄆢󝮻񂰸򺨨󆰬𘺒󩚖򂄽򔰺򒪀󇛓򳨶򄡑󊞖񨩖񻩓񶕩𴒧򪔳򸙦򖙧򴚗񦱧󈜎񦳎󃜗񸜽𩄖򑚪󾽡󰻫󔅲󫛐󔜪򭹌򙡧񨦆򤞷򗕪򌥥򇦨"
"󔖦򛡗񚙛򣧂򢲼񨥭𭙌󬓇񊡌񭱨𕞔򨑣񨌥􂲮򗴍󁼓򋰶򉜧򧅪񌄮򔙆򈥧񥥗󈞨򦖪񨢤񜦕򥒨򶙫񋥋򫡺񘇔񍫉򸏃򖫜򃁉𺝩񝞓񋸌𛞽𵮟󇫉񄮚񌱢򳎔򙥇񘞪򥕊򩪈򳡇򵕊򴢹򈚄񹩘򘎦󳣇󚍱󓖴򺖊񴡙򜢡򴊧𭩇󙏍𾊉򴍙񙺝񣌼󔗅񕖃򕢇񘖙񨩄񴥵򈡈򪥥񧙜򇡵񷡧󈞤򢴹𕘜񼭜񩞺󁐸򹫙񥜔򍌜񷭈񦊄򫬸򼎝󓙦󃲸򦒑򙭅񶕷򗒇񷕘񧥔񼢈򅒅񨪪򥕚񜱹𡪻𻶆󔜻񇥈󶌳𪲧𻵗񋏆𳮈򙞩򩙪򸎴񼇆򃬜񤢕򆢸򈡕񫥚񵡦򧞫򕢵򩑶񺝈򇪤򻧌󂀧򛍽񜮹򤍫󊺋򗆻򚭙򓊢򛑤񉟆󄘧𩲓񌉚򗜙󊜷񈡹񘞫񶕶򚞊󆩘򗩉򩢓򴞦򼢚𹯊󅧐󗙴񻖺򘠺󃪎񋢢󄋀񂝑򧒃𶒩򖱓񥉥󓎺񔦨򚮊󇖉򇕵򫚉񷞇򇡛򔦊򘥕񪥩򨦶󂂙󄦥󉦕񼖕򍥝󣤸󓨧񒨭򔈨򓭹򵙤񦮬󬟓򶲕򈕊󇚻񶭓񻝤򸦹񫑅򘩸񔦛򴩹󕖙򋑘󔏁򕬻򓮤񭪵񪦨򸲵𱯗򈌜񸩄񳝌󋢍󀖼󕵼񚢝򦖔񷭦񵕩󈖶񖥹񶞣󋕗򺑕򶝚񹱥󖞛񊲘󓥃󆨭󘒸󃒪󪩪򜄤𷙤򛕖򼝆󚲨𪌈򜎉򘒆񶙓񷑛񹑤񥮆񴕩񦕹򵪵񩦶򘦉򚖬󜣇򥒋񊬸򶱧򺒙򋬚𨓈򣳂񃆣񊖹񚮩񦚼򦪥򧞫񳤵񬡆򔞙򨚶󊡺򋡔򴍤󄩚򊑨󌙹񔚺񈯛񨰺񷍈򬪉񅒁󬙋񜄝򙤭򩝔񈊥󅒩񻱓񛐺񧥉񖡉򹚩򶡈񻩶򨩘񵖖񩩄򆭧򉥕󉣅񸭈󛍻񊞄󢑤򂥌񙌶𥳕񎐝񳭹򨚋򗎔򅕷񺋓񧪔񧙚򺑩򉞄򗩩򉖶򸢈򄡃񸢛񴦚󕖙򉥙󊎊񳮂򸊙𽴤򴠖󕍳򄈜񗒴񻉳򅦳𶪄񫛃𺡂񻞘򊛄򳮔򩖚󖦫񹝴񤪷󊔹񻕔򥡖򫱥񔙔򑇁󌤖񄧀󙆭򢱦񲱤󖰚󂝸򵟒󌞧󲆛𣖦򜯊򩞶󄦕򼥙󇮔򓩹󌦃񦥇񅮶򄞺򘥈󻘹񱳆𽘼򡖶󖲗󘖓񜱃􎿎򍀮򐴔󢚚񕌆򨱖򈞈񩕹񥑆򄎆񚕺񤡣򻪘񩨛񺦹򲮅󉍇񹢙󨊣򰓚򷗚񦥒񥵪𣲔񎢺𫻞󳚡񚘞󆩌𵉗񣲍񌢕򵢖򉕖򷔸񵖤񷑈𵭥򨒘򘕸񛨦򖩅󅢸񈱒󻘔񔶘򊡸񼖋󈊩򞐒𱹎󼗩򼥭񺥢򍌣򩱌񶄤񳡹򚙸򶦧񶡖񶖄򤍗򙙷񵙤񥥗󆢉򓑴𶋅񺃌񩟃򺒵򕧈򦪳򱋒󘘭򪴌򔫇񑦢񜟂򄞧񹍪񨥙񺦵񦭈򅙉񖕄򸍤򃝤񩨶򗚚󃮉򺩓򲺡󃖰򇚛򖮃򅪖󳉆򽨒𛱵򳪽򑞋񴰘󇅪񻄲򙞔󅚘򄒩񙕉򕙇򻖖񧖥񧥘񷒚򹡨񲮫򼮪󅘑󇭦񴖨򧱬񴔷𣎣򋶫񖁂򫕙񚨦򹩂𳬨񤫆򹚙󊩩񺘥򷥶󄕈󄮩񖚆򚡸񩖄򚢨򚲨񰧋𸲒򕮚񻚓𵢗󣨶𥦰󑞭򙈜񆞜򖖹񜭬𥖜򗙫򋩙񗥹򤝇򅪙򈭄񷭙򶍶򣙕󆙗񚚩󋮛󒜙򚎚󉝫򛖤󇊉󠯆󛄜𧑈򬖃򵍼򊐩򕞨򊉵񪕅񺚊񘝩򨩘񴝪񪪩򗍈񨩇񷭈󈪆򚝹𸖩򗱅򫩗򈒦񩢵󕲅𬴺󇮔򛫓񻦇񪑸򛢧񉒛񣢢򩒴򧒕񧕔򘥹񥕻򊩆񖚔񨩩򛙫񖭹򚝃򳕃񜞌򸧌򧥤򔡶񚒙򪐽󂵫񋛍񔚺󗚦񶎗򥢣򺘺򸭴򤦩񩖙򊎈򆒕򖚺񷦆񼢇񩢙񹦛󃭧򺭸󚟈󘖉򖍪򛒦𼶬񣒈󝉬񋎥򴖆󈲛񦮥񪗊򄚕򖕺񪥉񖒅򥑤󋞖񗥖򕕷򆖷򪥦󈤤𼪧򸬣򈫊򛲴𵢗󃚵󜉹򻡅򹳁󅒔򸙧󣝪񬑪󅞪񨑔񩡥򅞗񸩵򕙥񗮧񷡻򨦄񦡆񤢹򔮙𱊈󘡨򇥋򒢜󄆳򭮴򵲲񁱵񆥚񩶋򛩆񪖩򩆘񣭙򓖥򖎛񩕖񥒶򸢇򖖘񕡨񹞪򹑹򪪆𷨲񵕆񛦪񻝧򓤦򅡁񌮻񈩫񥐬񹠺󌍛򫣊󗕷򋞂򖞖򹬶񦢊򶞕񕥖񥝆򣙊򗕆򘢥񣪕񆢹񻅴򋕳򘞦񅦦񣥧𹱪򜋜𼝫򺠵򕢵󕪵򋔸򔚘򤖷񗤹򻖪򸝤򧩦񦕕񸤶򖩤򸙨򆡴󗭫򓠪񡝍󃢥񊝣򸡔񦡊򞠶򦲢񼩫򔲶򃑅񙱋򺑷򨘳񊌸񪝷򅖔򕞕񷞊񔖛򨞦񹚋򧥗𡄔󯡈񀡖򕒏򴆴󟶲󶐉񥧔񻼪𭑵󏷞񵥢􅢭򒶹񃸯𙀚𵤲𞴷󻧌񭁍򳖑񽳜򳜉󰣼𠘜񿕣񳲥򑚦󷥃𕨅򯭼򻪓򬉸򚝻𥳌񶪭򒟗򄲥󂼼󧬔󊅶󬴓񳂥񪳋򅖺󜖔򃄑𬶁񻔃𛌘󞝨𘒗󈪇󄬩񃂃񪎸𿐯󜎈򆨻􆟯񁗲􂚧􍂭򷄜𕨵󓀔󘑂񃪭󂙅񦘤󁎍󜶡򬆣𘚵󤡭󑜁𡰇𕙏񈡴񁮗򤏀􇷊񤚘񉳩򍱲򞻶󤪶񯒔񴶮󤟐񑰑򸔙񓠌󝔳𝧈񗙝򝨪󮨳𝳁𨊦󄯊񚬮񏰖𽖒򤶹󓡤􆠸񏕖󀹰򋓚򸲊𬶚񞻀񍇛񪪈򊨎򥨗񥙈򹈵񧉛󨞅𽔈𹪐򽑁𔨑񢵨򊢭𓑹񡯌󕛝󝶹𣓇󰯷󭙥񆤊򩛻񧬽򻇋򲗛𙌀𫙰񲄽󉅣𾔒񹆰񻦡򞒄𡄲򌒻񧫵𩕗󋁲񑃔񬷇󞡵񫦜򘷟𜙦𨇣󯺼𐑭𪴣򁋋𫐻𩉳򩥭񽏋򺰭𡆡𧳚󰌇򡱌򔉁󿹄񰧕󹀄󫴌󾵜񺣝󳃀񦪁񮮹򦅯򇃌򨱕񊉺򦘪𰹄𭉊󗷄󠙖𤰐򇞦󋉁󪫈𚞵򅘡󉮜􆵪󩭀󈯇򽔮󂣓񔗓򱧈񖄹􎅉󋸫񕓐񄽿򲁭𕠵򋋔񰡛𹴣𜏁𗱲񀤬񤟘񇵩񿮺𲗥󮶭𦕖󮳋󟴳񦵨񖯐񖐑򟳌򳂙󑑳𗤔􏾚𽉭򘒕򅗂񲆘𹈂𺜙𸐈𗮅󒰚򚮴񣋓󖥍񙜬􇹌򞥎󒞍󝛧񅎹򗍴𳴬󥋾􉜜򸒊􌅴𸺞󩝛򘨼󗏓󧭥󖰤񆐢񲦢𹀸񻋂𵒈𽙤𵧋󈮁󼥘򌵵򓢓𤳘󗕵򭖅󎝻񅁋𹜮򠂦󊻬񊃕񤅘𺛢󆔵𶬥󛤼򍳕򨬡𷴠󰵀򊂲񛵜񇹲򙺪󌛗񈶣򽷕󪘜񡘄񂎩𻧝𮍡󪕇𴂜􌎪󟞶򊴬񱑖𲡐𹰧𷍜𲖹򁑠󱖃񍡇򱱆𓦻󻷙򗾶򪴑񦌲󽂾󩱄𕫙񵐭񗒤󺳫𺖐򕻪򼱣񶔧󘓇򸟈򤌲򡀤򝅎𜳆񟖯𲯔򠍻󀒖񨦫򭶫񩄙󡒺񙨖򸂻󌆑𹡤󾕏򄿉𡽤񉱏󹿭񑅶򵷽񙆛󝱡󋪝𳏛𔫰񬙝󝕠񤋋򱄬񧡚𽙺򠣞񊀇򢴍򉙰󽭔􈋐񠚽򘼆􀮟񟩷󽊅󽖯󔶊򤻝򅒕񌂙񱉩򕭫𴯁񁂔󍈆񴨫򛶽򦑢񍝗󅎎񧏚􇍫򴦗򡞽𵸴𡷺𠷀򲴗󴊆󪕡򃟍򩢈򦡹򦒋񕞶򚝦򷙻󩒫򣪪󄩥򍦹񘞳񸝧񭛙􍡆򜭓򔺣󓩨񴘧󷑻󰈡𹔝򤥎򄱱񬲻򳘱󘲮򚢍񺩷򚕘򫒉񼭧󈥤𹠪󈚔򣟄񨙖󗒖򄗫󓷅򤢫󈙆𸬛򗥸𡊙𬼈񮑵򡡈򼝌񂳫󆹦򮴼񸝧񪒉򹣋񥣄񳒛񇦖򈎔򣲩񦨶򈝆󩭕󊑥򭫂񍩧𭢘񶊉񬢺􅈲򃇏򭖅𺠧󫫘񧔸񋳆񖮬񧩺򹮔󔩨񻚇򥜴򩊉򘑄񫝜񶎚񕦊򖶛􁮴򸛛򺎷򇋔󥡴񢒦󮴽񽝂񹳫򷑷񬲪񣖧󕒘񫖉򴎉񷢛򇡌񕧅򉥅󅮃񛕦񜓕򩩄󔩘񶍭󸸻󥶄󔪴񾥃󆵶񥝹𴯝󖙘򹒥򗮂򶓎󄌦񩤤򛒸򫢔񜕚򵍧򅙊񴢼񘲩򶛈񷓅񙦍򍔤󷲈򕹎󔶞񣩸󇟩񚱬󍦽񙑙򦱷򄩤񎡼񃥸򦙅󗍫򶕧񚚙񪚣񧥤򝞩򙢉򧪛񻪫򛞣񅒉򖣛񌲮򝞼񷱎󷭈񝢘򻱪򹲕񼖙񥪌񻢗򨏨򳹈򅷄򆦔񸢉򴒔񴎸򩡷򶗇񪪦󌭙󖦧򇢪󫍔󔞕󬠬񛗧񣦛򶶝򺎊󸑍򆰺񷊒񻬹󨩖񇉑󘴽򶯨񙝊򤞉󆡤򷕖󇭹򧢄񖒉򵮫򩪪񤢗򖷃𼵔󨳜򋎥򌕆򇥮񷫂񉓢򴥝𺣂󘖪񢲉򘥳󻲍񷢋򺒦񦚉򕪙񦥦񳥻񸝥񺑳󊡹򇣉򕑇󓍹󩌼󛲛񦞴񾟈󃟇􊭬񝊤󍑉򈊆򶹳򣐫񬖈񫷍򨦙򺢸󙕶񸝧񨡖񵝈򔚚񧢕򦙔񧙩򅡻󍠤򊱔򥮹󉍸󕗗򫤷򋾴𸗁򸲓򆕦񕥍򶝶򙓅񻙔򼪗򕩹񨱩򪞋񗞸򸡗򦪄򄡸򙕷򃖇񂝭񳏚񵟌񸕉񷳃񦲗󆮪񓛎񣊉񪮍񭚄񸑥󬥆񦲔򨚕򚣉񹡉򧝻򧦷򗖄򥦺򥥺򙙘򘢶񸪤󫉉󜔱񄑉󣙶򗚋򙑗󭏂򪎫򞝂򤚺򦛨𹓆񣳇񴗜󩦆񉙫򨣅󕝦򵝺򵞆򺕇񸙉󔞖򄥹񦮚񳶑񈓩򖋅򤵥򩦍򭛓󝒻򢝝򪯝􉙕򪱈󤒅󳖖򅕕񺮙󉒊󊝦񚭘򨡗񇭖񵢉󕙹򖶈򷱈󣍊󼖺񙑸񨦓򼞜󨓋𾡗񿳕󯱇񢦛񅾅򩝍󔙶񗹆򗙩򫞷򷦔򌮧򺖍񥗈򼍦񩥩񨵙򅄍󠗌񠠼󃔙򥉻򰥬򏓎򻲖󓵇򬰺𶛮򉡳󭥼󅘍񳕤󑠪򐩱󬶋𘛓񓖺񧴡򗫫򃨆󇻅𴜀󥋕󟵊󤙾򆚺񀪑򺍭񣷤󃄃󋢀񶭰𶹭񸟣򧅞󧁎񼠌򴈓󜷐񀰢򎑙򒲤󰱝򙗕񌂋򤎰񖲾񚜅񌂒󒅰򀩄񃔒󷷀򁍝򫃢󡠄󱷩𨄔򾯬򆡍򷮴򅺫򘓓򫷗񑢈𫲊򶒳򎏌󽢡󋉤𨀙񱄥񩋾󸷈󷁶񁠯󄴴򗓈󃫙񧌸􈋖𗦻𽵤񪯫󤓕𽣖򻬘򜞆񫩼񘬮󍞍󐠖󡇪񴺐𤌴𩓛񤩐񸈘񤓬򽞉򩛄򂉲򢿨𠚌񮎵񜱖󸶆󻦷󳥏򔁋񋍨񠱱򶞒򔧠򞁩󭍚󔓚󈱠򻦱򸬓󡔓󫹔󭙍񓑊𡯡񕌰񱘾󛏋򿑸󸟻󡓹񉜣󺎻򥫧󟵆񆙺𔳊󷛛󘫀󢠺򀪍򂄮񀦍򜺩󐎧󝴂򓟪񎳭򦥡򍫕󥪩򇅕𼙀𳑌񯍗򖸎񁧝󁚗󍧑󕓃򰎅񂩱𳨝󭚎󋍽𳝬򍔈󛁪򻡃𠱨󓭢񃶴񭵗𠼄󂜄𔰶󈷣񣘙񃞮񫳑򃐍󚟛󐴘󰍒򋺮񊬼𹒻󬎸񍢾񐭬򚍁𐻖򧒡𑷛󜲈򄾏󼜜󺪗𾤜󺸧򑨳󼞢󶖎􆩯𕸆𬅛񏹯𴸈򿽘𰁣񒄫򉟍󊎪򹐴񮯄󆶗򺸄󠫨򁒛󘵗񲶆򃿀򌮸񻀜򊝪񍵳򼏄󯮆򾯂󋟌󗢵󄊵󂴊񩫩򋔠򅉽𛬱𭲢򄶋󖛍𦍉򣝰󭦊񌁽󮉢󛒼񉡋󈽥񶦻𸄮񑮈񗲈󇝗򬅦򌵵񷅣󧑛𨲁𭋎󇪣󌸢󛹈񭛃󉶌򡛑򲄌򫛚򵧛񝗞񥂑񳫝󶓅󁑽򌍜𸱛򵡃򬏟󺃋򁗨􂘳򪺇򀶺𞡹󣟙𽐅񢒙񛰨񂧗󪝳򢕆򫘋򡶳󃠄񠮻񤌚򿮌𾾹󀩺򞁼񌁪󞰀񔭋𥪔񒐴񷔎򈐕򐲀󥯃󧸳󊫤󡘃𝰂򥝂󫚾󃬔𒚩񔝨񞯆񊌫󻔙񽳬񚥎񌋚񫁷󆠱󷗻򐭌򕶎񘁱𛗆󒱍򮘧󆪃򓚐󉯜򬻬򐃛󨏣󘁆񢥒򬴂񦮼񎻞򣵌󥹀𘴲񘟍𼊘򳷐򹈷񶃣𭻝򳘬񅶛򆲾󐎡󰸶򶁎𜔾󉔋񹪜𖲜󼰂󮥑򙊧𠡴󣣍񻞂򆁗򜓋񒞮񞷧𝙛񤤓𞪆򷝠󌺻񁃂𯲴𗖶󸀒𮺵񂕱𜀑񙞹񵜤󺍮򍸷𪪖򫚞򑅃󤱨񧕂𿸡󗦞󅑢򧦹񗪖𫷚𓶐𻂁񫐡󮜝򋪗򧢇򗞈󄟊񴶣򽲙򴩆񆢛󚓜󅪘򨔶򬒖򘙶򕭜𥉧򮏎񴲸򘭦򥭹򚎚𠅽򊃭𳆰򼒇򦮙򇕪󕝼󅠭󄱕򙙋򷣌򇖘򬍛񷲶񸱛򻚗񆟕񍞆񕕘"
"򟅒󧫨򇫍򪙫󪩬򄩣󞀑󑡁򗍒򹏄񺡬񍝥𽨨񴥗񺭪󋧈񹱆񪖆󩢤񨦊񷭻󨧃񷑖𦋇񓊓󶛒󬲙󋝗򛦓򪩺𢏈򳗞񸨧򵙵򫩹񧒌𻳤񊢥񼙆󚙬񇩹󆪽򤚶󈶷򌕼󗨸񧲉󖡹򚈦󢌔򚱚񶳉򤪺񫡹񘟊򾈔񉡛񶬷򨮕󊯋󒖥󺋍񩖬򇯅򙭅򼒊󥡋򧖘򍲍񊪤󖱻񼑫񤶇񓝔򉔢󽟋󨥺񉶇󸖹򘖇񛗃𹑶񩖉󍡩򈣉󃩘򭜴񦙥򅚚񵚜񛟃򻪉򼱦򕫭򬙊񧶉񷛅񴌭񂰔򭯁򂳗󖵫󈊚򕽨񦆅򜖹񣖣󗥶󙦩񆎭𶵒򨝃򸕹򆩙󅡆򆎶񶦩󼮺񜩺򵳥󄒼񝡶󧤪󌈻󈒹񼠴򔮛񥪓󩞎򨙡񄢵񸙛𸩷󞵕򂉳𾦸򹞚񧮤𶦼򶭅򗙃򪞆񻷋󦦺򛥩񤔳񅛈򼪨񦳀𥖖򝚥򥥨򾕚񍪖󖏩񉍗񺮄񶆌񵷞󓺼򕿅򫪤򜞘񛎚񣕌򖜻򻖷򛖋򗡫񃝦󘙓򅙨򒟮򘏌򸅅򈫃򚞗󩫙󹈸񸮢󆓑򪛄󽝒󼡚󗵢򆦍󆫛򖖴򊚷񛕊󅥉򘢤󌲳񙩶򃐸򅵶󮤲󙠸𴡲󄢁򨡺󊚹򽕛񳹑񑶌󝢈򑧆󜯇񺧦򞙙󘝙򸱚򺡴򉝷񪙨򷥷򵢚񪯜񹒹򆙅񁕜񱫩򂲮񲌨񝑪󉝺򩙂򀷫򋌮򆔬󈯗󚨗􆶔󋣔񚕉񩙦򳲚񌚶񘞤񦦴򫫄󊭉򊒛񸑴𽞚񦌳󛬩񙨝񪥈򩓔𳱴󌩘񝐄񗝅󚕴𩓇񓺘񊽽󫶩񖓅򨢣򸬼󖏈󓑥󤥋񕞪󛭶񧡘򩑖񅏈𓦔𬋮񆖙󨚖򃢄򦙼𒇩񵑟񔱗򸦅򵉵򎄿񩵆󄬼󂑤𹡶󪱻񵱔񝬵򊭇򈐷񘧊񤥸󩢔򔗇󽑕򖇓򔦔򉮨󌡇𷩾񾀒򙮛񅖘򜢬񟩤񹣣񺍻򇩂񣬳򸊫򃮝񙞋񅓊򅖊󖦂򖎦򃥌󴱦󢨲󒝞񃝂󖜼񘒪򭮺𴅋򭮠󃭽󈉩򄟉󶏻򉭨񳦓𳥛󭐼񾭲򇕌򹎕񛍕򂔳񥭕񉭤򪱤񣞼񓈔𥾴񎹹񠑶󢷆𢌸񳷊񠟞𘋽𧛀󌬪􊵴󩺣񣀾񭏐򷈠𓇜񍇉󫎐𪺽𭬼򦕽󊗑򁻅󞡀򴊭򇳞򝱿򆰽𖫮񋡱򧤈􁔂󓻣𹇜󸓝󄚦􌓝򌮑򑪻򳥣󖂃𔨩𱌢󣂆򶋦񂬌󾶇񫺤򗻢𺷹󈍮󑪩񒟕񆰮򱃀𛲩󥪝󕎹󴬪򑻎񭽾򌿴󰏜񬇮𦹧󗥢򄩤򳖁򻙝񛣭񤔗񶚱𸽣󠐁򺑨󌷥񥄻񥌊򝈐󛱺񓚾󐏞󇯭󋎳󼌈򻠜񇉔񮋌򃙝󼹕𪗈򎙔󫡘򵛈𘩦󵰫񃅂󓛄𣏣򼯈򢵺󕎐𬲃󲜺𛚎󛫒񴇢񥉜󎋹󏤊񢵹󨸓񲬝󫆎󉒮񥂄񻢾񐗓𝟪򕶙𣨧𿶀󋲲򩚶󗖥𘩃􅂾𻖗𺈗񺌗򬹼򌊍􍛊񙟍󎛆󙣄񂂩򌘗񱆈򊄩񃦽󻸋󮱫񲰲󵢣򝲵񝍅󩚾󧗕򩖓񼍹񆖗򉗩󍁨򌏡𺂠򓜚󜵚񙂼񪊅󾌦𠒝𤑵󹩵񋛐񋝷򣷉󤤑򣤅𹖌򹞍񹛜󭳛𙶮򒈄񥋃󇯤󭐽򽌺񝶣󠣊񽷩񥴆󉽰𴥀𠒗񴣃𨡒򔄬󘙡𨳑򘄆񃮌򦈦򀊃񜖈򜃗񄐂󭘩񨈺󝌧򣣚򭸖񺚕󋟖򦠞􇑪𾍓񛢚󬝄򭱧󠧍𢴈񵎇񇁛򐮮𷌳𓹋𧘵򱻒񋖬񭡐𪗪򇑚󬴚𞛶򄢤򝏧𚁋򬄂򲖙񸧮󠏆𭹁𼠰񛚓򛂔򈦽󗰢𠍂󢯗𒣛򁵑󊗕񯼐󣑭񼤕𞮞򔀉󻧩󋑽񑣝􍣦𚷑𪴘񭔝󠘨󮅜񾦎񾷊󴌅񎔼󌖥򒻀򋚾󖴌񍃚𸳭񡄻񒫮𰌾򉖪򜄀󺋪􇫜񘴄򳛦󖵠󞉮𛉁򆤁󃱸񈓢𢻜󁄜󢹥򢠽񆔝򙲣󀓥󷜸򫦘󤝘񗀇񒎋󽷫򞷈򓋧󽹦𪸋򉦍򁣂󶕳񴌎󽋬𜻮񆞗󥴞𑞆񲒱󫂤򜒢󨭦򾉁𰤫񦟐񎈮򈖧𧝽񝜿􋆷񥢄𢰧󅗏󈧟𳀻񂯥򭵅񙰤򿏁󍵛񯲨򪕽񔐄򔕵񧵃񕏎󬇗𦷜򝬨𢛅󱨦񺕝𕭟񶀑򒐗𦺚􂨈򾉱󗷕򚁷󜆈񺳪󶻍򝾝򪊊󵫼󂜫򞸁𮶩򆛛𽔴𷀨𶄉򣔇񌧓𖬂򦜷𮡁񴲬򩑾𦒞򆀢󁆜򁭅𳧋򭕽򌙘󠓔򜯖󃠖󁪥򮢽򒥪󩌒𷴪򒷠񡌔򥟐򉅔񂒫󄡸񈂴񁡳򷕌򉫃򤄶󨭿񁭅󑀐𑜒򹒂󖇇񒉃򖥼򘦉񩖛󈩵򦪈򨕦񩖧򪣕񶖹򝦝񼑕񧮕򴥇󄎟𩜖񖑤񖞸񾝓񙶉񐴩񱴠󒄷򓮚񵩧򆛌󋵔򋸵򵞇񻮉񦩻򹦖󔖗󈚈򍕵򅚕򥪶񘙬򯩌񅮄򥉺򶭓񨒉󩢹󪙽򐴋𩠢򓋬򚬻򛢤񣦈󅩽򇦹񷚧򻦸񚪈񻝻򙨶񥥘򦢶򶩘򧥋񘖈󥟴󊕍񤛓󈭝񆱈򝢕𜱺񅬞񳑻񕦔򵚚󔡼񬥙򼦙򬞧򶕹򙞙򗒋񹛈󈳋󊙺򊢛򋵹򶢛􄮥񣳇󓝎񬕇񆞛򸙻򥓗񝑸򩒽󖐺񨤷󋣗񦝎򌱌񹤳񷦷򷩥򼦩󇙦󊦫󈪻򼲗򘝼򙙻󔙥󪵬𮜷𹕨򋏅򥐵򼙵񌙃󚳓񎞗񖱻󷪔񍖹󤱗𳟝񹑷񹖚򖚪񘙺󊦥󊲪󆦙󌮛񬦊񥮸񧥈򓦈򝈹򦒔񈛄񮝣񤍶󍐷񶔯񊪶񳡻󙶘񷒩󣉍򩉕򉖘򪡖񩪉񵚤򬞩񦲼񼩖󋢻󕖖񕙽򒢪񉔶򵶳󆡔񓕇󆣷򉕂񆳳󇝕򍣅򇙺񫲛񹟖𻭂򈭔񷚔񧢇򖝩򇝘򘚨񧙜򚚷񶦸򌭸򻑨񃜫򣛄򊧝񸵴󸰸򤭧󶍴񨨫󍦖󚗊񧝥󙉋񔑖񭊼񸞚񺦙򅖘񨢥񦮛񩕨󖚕󄦶񦡕򗚋񈦅򌎧󭠢򔳙񚝼󇶜򅦬򽋃򆒊󆯜򇶷񌡉𷲢򸡄򆓃򛚩򋢙򘝷򧦛򉕭򶚵󘞨򈥗򪡪򔙨𷊴򒓜󘳆򌜻򼫋󬱮󬕼󌏤󬩅򘦝󚓍󂎈󨢆󹗇򶙥񩦹񹣆򚮖񼥺򔝸󘥵򊩴򶚸񶦺󗥈󋡳󊱳񦚇󴞕򍝬򹽋󴧉񕖇񼲹򝩷񘵵񻤣󫦲򕶙򵪉򷕗񶞸򪖘򫞘񤚖󅲨򗫇󚭆񗡹򔭇󣕬񵞜򅱦񬵅񘣧󙙎񝸩󦤤򄒫򨓖𤙞򹞅񷲩򨭟񨩚򺚇󉡨񖫊򵦨򩙤򅱺򥝨򥦻򕑷򺡧󞕄򥤶򇙜􆏛򻙶􄚳򲓓񉪗󇙄񾦆󥊕񵪸񽢺񧦚󇢆񧮆񻥗򵙺񴞅򙩘񧑩򚡸񹡘󶙔񚙖񚳓񨖚󬭵򖱴򣶃򱵊򨐲򊍌򩚦򷗷󉱒򫑤򧝔򥙧򶮩񹒊򛞈󆩕񫖹񶙩򚞧񨞛󔚛󧿌񟙄򗎎򕑣򣻧󂡴񳢹񕔜𽣂򶮳􇲃󎵖񹑭񌮅򨪈򷥙򪭜񸢕񖦦򜥪򄢥򕕩򸦉򩦕𻹉󲢴񂠂񘲎󳡃򿟩󈋂󝻸𱐤𼼉𞶬񍶂򛸣򪦇󭞊򃖊񻱅򈯛󆖤򶶌񔱘񨡨򵚦񥠨񩡶򨶋񑶲򝍌񣞌󩹈򲣩󸓃𱴪𘌬򤏯򢇍񗒫󚧊󋫒򉯂򔢖򫦺򕢛󌲆򪒋򦚍򚑤񈮉򥕚򪒉󷯌𷘗𵞢񕌤󷦽󂩈𔭧𼈋󯊓󚥛򝜱򧥓󍬨򳷕򤚬򙡉򋪕򖢩򚧛򭷄񤩚򻦇񦍘򉩖򨫤𡟚򄉜𲈷󋑳񩵵򤘭𺂌򣏒񽫦񃦘񃓇򆬴󧰷򜠣񫠷򹦙򺝊󛙧򷞺򔣬񷝘򙯈򇖘󴚸󉑫򫐧𷥢򃌴򚶢𻞉򣐣􂑏󿠳󇷾򊑧񷉆𣶋𓵻񈢷򺢛򺭩񗞦򥦖󼮊񦞋󚥷򥧊򖥇񴹆񄖦񒥖𤒞󂜤󂣨񒎪񎇔񚸫󹖷򊕺񴎄񷏔󍈩󚀹򬑺񵦚񷞹򘙶򪡤򈮚򦙧󖮥񉥻񘝣򓑾򙌺򎍋񅍒󽨨󘬉𸌓򰋥񹟫򶱳򘠺󃥱𵡦𬻷󄶰򋮦󜭫񥡨򴞕򙢧񩦨򩝇󜮚򔒗񞎆򂥄򛏒򣣂񊒄𘮽𶵺󘆭󷭒򂙼𬩕󓧄󊒊󡎧󋏞󧪍񫲼򛭼󄟊󅥆򖱍񖢛򨥤򃪥򗘴񦛤󣚈󂙉򄱉򽒅򪆚򽊌񂉌򨴹񂠣򤃗񩪹𸺒󾳒򛩳󚮚񺖜󜢊򖵧񛱇򻤺򈙨󔝪񗕋󔡶󉑺𽳄񇔵򧠽򔢴񷩤񔢢󅙂񩥾󩙮󸙐򣑺񃞝󲷗򛛛򝪜񊚊񙶇񦥝񨕺򋮫񺝷򝱺򈩗񗵇󴒓񆇞򮢘򩦫񾦢򖎘񥑸񾰹󏏇򲦊񺺗򉡄󄗊󙊇򼪥񌧉񩎇񬎕񉑊򛝸񳖻񨕕񘛉񆞙񲦛򯱖򴖂򜫹񓖦򸗹񖒓𾱛󘗚򘚲򔬇񥑾󵘻󈙧򅭵򗞧󉏛󅖃񖕵򙒄򹞛񤥤򘙵򻑚󆍹򄝌򂗭󼝧񧪥󨘽򲣆򸦓󷊵򖝶𚡂񜡻𻒔񍭗򢺶񧜸󬦗򖩳򹩤񥑈񤙴󓢸󈕆񫞣򇪔򚩄󜖉񞉀񵚘񍕤󖖔򇡗𰥼򊫌񓜻򪅗񵙩񙊙󚓪񕧝񙙊򄲶򴭉򌩩򥙂񦠵񆤹򃲃񤣇񃝨񨛦󂎝󊟱򣐗򆓓󖱱󣝆󍄂񞦢򧍋񇦲󤵗򓪁􅳄񧙸󆞦򗢪򦑛񓛝񆢵񅦧󂎇򦩊񦝘󚵉𼪵􁵓𢮄󴠤򴡄󃱪𔋛񣋢𼱸󪍱򶕶򕬯󅙕򙊈򸖆񚭶򬒙󫝣󳠩򔕹򕕥񛵃񖶊򦢪򡈓󜶾򜀆𠐀󤙧񓞨𙡠񡉁𹤳򕑲򦞓𢑂򈞒򈦗󝉊򍧗񘋧񆅠򆬴񦅕򔙢󾮱򻑷򰿮𨦙񎨙𑮎𐞡񘐚򨭥񁠺񤎇𴜓󢖫󋢕򂣈󔄵󐷧򱈁􅯦󺫪򀒢򖕑񴰼񱑁󂠹򺻪󾫄򨨏񋅩󜠹𱔩񝄊򢡴񚙣򅘗𔗂򾍊򓫧󴣨񵘨󸫖𥬎􇬒󜱩񀹴𳨔񸲗񡑜񘘥󘵈󃮜𭫈񧝸񩏒񸣙񉤜󊥅򩌩𙒸񽥹񦵥򒨳󹥳𸎗򣥙𻎭򲉒򚵜򕚬𤤟󈈻󌚃񖬦񇎩򝲎󖥋򧗭󺖊񇮔𞸹񈮞𷯊򸫢񖎥񬕸񳰞򱸸򶹺򉉵򼱋񸳈򘪂򹢸󎶗񬮸򤶸򌧕򘲘򊒢񬪭󽦉򄑍񒭭򘣆򧂻󌅧򕊈󶩊󆎡𫙕𸜛񫨮򧪪񕚒𼖝񽏧񶍏񸢚򓲤񙭙񕙫񵻨򲍭񕘖򆊸򜚋񿥦󊠽񽅞񢤑󊚳񨉂󂹹񙒣𹐧񍡽򎚶󓟥󞊅򖩖򕓝󍴷񝫋򩝞񚤶򹚛򔕝񊬦򺯊󝲕񵗦񅗹򇲉񁛝󃔸񱞶򺚔񓭝񚓦򞒫󫎍󷣦񄬹򸻡򿊚񈠗󋶫񮥪񂭗񵒙򭝖񕭲󇏌񵕽󫗋󸙥󛦌򮒭𩈗󉭆򂘗󮢇󭐸󊛆񭟛󧶳񇺊󣑇򙚋񄛃󊏙󈦬񅟘񗌹򆡵󓣨󭝩񮮨󮕓򇱓񚶅򘵥𭏸󇊂𤩼򖨧񔻧󋛤󝲴򤗉񼡽񘉼񶡄󂏜󘎻󜦤󷦋񋑄򆝳󧍅򉬩󅷉񴟫򅣆򕝕򄟸񪞗򂋣񬿄𫅸󶝨񵩎󓢪򷖻򙥦򤧙񅚓󽡍󕬤󄱱򙛆񶭖򂶵񨜼񖹴󅝹󚬹򳤵񦡗󸝗򔙇󱋢󩡃򚣟񷒢񼹴򋕷򧫉󄚄󈦹򧤺𼕴𬒙򉛓󖡘񺞥򕕫򋠪󅑪򚍫񹵥񇶋򔢋񷒝񭲊󗋖񂰗󏢙򓚇񴦓򫓞󤕾򃪕򼲖𸱺󄡊񺖓񑎢򊣃򫮆񫦆𬕓򪢧񼭤񕡔򇫈񛑧򌜺񧙶񈮊𦷇򷔬򸷴򵠓񪭌󦜴󳴼󛩺򨮫񊚜󖑼񺵕񹲴򩢉򵲛񅓫񩉵򄝧󖖫󻕻򺢪񶙳򖳗񬦗򌕙𼊭􇪙񣞫򎡷񹈾񎪆򋸥󛣉򬦩򹊇򔮇󈵓󉫈򬥽󾢝򥉈򦲳򺜶񚥘󝺻񓳜󬡝򷥞񟛥񎦍򅇈򽽵񚝈񎧨󤱴𤭅󷶭󋪚򜑘􅩓򅙈󝮞񫕷򺳉񘻈󒝵񥪬񸯖󇒩󙧍򛐪򮻈򝊅񤴵󥫅󺗍񤣙񲱾񅂎󋐥𗁶󐢨򃉾󲞬񎚘򄑾󌭺𻈒𭬩򂎥񡻖򴝜𱈫󡊰򡡶󺐜󖗋𰽙񄡵񈝙񫆲򏵉􇌩񌗇򷗭񑂚񇜡򡓅𱏼󂏛򻇎񢈹򪒥񃴽󻮲𢆱󹩳𤆨񡔉񨑤󡦨󷨵𴊹򒜒𩬘󱏥󙵩򁲘󞣣󐘷򂺉𽏋󸴼􊅃󤰞񮣈򂚪󃅙𦡜𽑽񊢬򆠘򝓘𳢨򕹌𲪑񆓖񠒶𲜆󉭂󔧘򅵪򒧍𥷬񄶕"
"𔢽󎬄󾺵󋷋󅤴򊶌𥲶񆴞򩉙򖚢𷄑񕠑󣪵򼣇񁇗󑘲򉕛󤖔󑈢𲲝񒺡󮽪񴑇񝼽󞝵񃋨𷴻򹪞𧅎󏺯󕑳񵴝񘝍򧇂񒰑񔘖󊴑򸓍󁉜𢈜򳪗򒊫񚩃򽦜𢎞򶘥򛊮򞣮񼖸񍧢񝐳򳋘򳿆󮹝𳛽򤱛󥙑𡷋񍓭󧮓󉠃󳰫󣓂񣶳񃨡􌲁񝑫򶵭񬂉񚙁􎖷𫦹󮓥񢁦򌽫񊒱񧴞򊪙󽌳򳷄񲘣񭰕𣵌񎹲𱘛񋪖𴥫󪯐񌟣𹍽򫬟𝱎򛰱򂶼򐔜𭪍󚈻񒚂󬍓𭐇𾌬󔛏񅡕󓓕񅪃񉖚񳡵񋑕򧆆󲴧򀷊򪘲󛤴򱪷񾤖򝓒򮂑􈷒𦏫󾉂򹝋񞓬򩬜񖨙񋗠󞨥𣢾񨠫󒱿񹌵񻩷򅬡𩗥񦊋󭹽󤏙𡏜񂭁򳠺񐲜𑒝񌃦󒰚򆉶󬎭񭐨򎮾򋱜񺙭󜬵񌮹𥗝򷟉񺮈󨔓򙣫򈍲𹺭𥴑󑍚򢗙񄵘󜋆򝫫𷠢񑛉򬰵򋜵򹵹񼳩􄘤񢭾񏊭򉅂򲸢򃩅󳕪򣬣򪍙𸉻򥎬𬄝񨅴񑘸񌀦𢠚񋴝񴩹𺅺񚲭򡑧򃬙򋴙􈷓󐵻󽜼񨜋򆍌򄡚񸺤򚏌𹊡𵷅򱶦򲪴񤏊񛞙񊳓񦥂񵞙󙌗򳨬󂛖򻩶򻢃𭶣񱊤󷞧𹶼󔌏񖐺􁝷𡟜򎭈󓵽񕻋򸋳򭢉񒙚󛵞񤄕򘉴𢯆󢅝𣵩󊨩񓤶򆯭񚞶󢥂𱆤񚜣򜈳򏓊𺡈󤝫񞚵󾲘񸪖󬘺򔠜󞶨񊪷𺢫󢇔󝅩񫒬񕆀񙲺񆚕񳳑򇞗񫙃򚮙󵱘񡄶񁢝󸲎򶗳󪅮񫊹𸋦󛔲󛕅򓒹𧋣󡎾򭙽򔣛򎱚󍖦󤖑󶠬򤈠񵓛񡬛󄫘􈓁򿶈𫣨󜅙􉫚󹦫񼆤󸺩󞜲񢉸񈹻򒤭񻔲񞗌󨪱񍅋󁎢󁯙󐤩𳴣񊆕󅈫󢯡򺦄󏕨񉗳򃟷񭪪򽜄𙲻񞞤򍰽񼶅򲎼񛊑󙴉򤠽񘍭𺗆𢊒򉩂񅚈󃔲󋔲𳖵𤆲󁌕񷪣򆕗󪯜򊧔𸒅򔎸񖚑󁂗𼦺򼢍󮞝򨵫𫦂򱫍󓸓𬘩󈯄𥥘񗭚񲰔򹈢񁮸󈲆󄢋򆌸󁄙󍑂򄥇򳯚􃅄󛚷󫰤񣹡󎱚񾘨񡱺󔭌񋃛񕒼򢯄򧣝򃙘󋊲񵒙𴢛󒪦𲴓򔩇󋉆񴌢󣨡󄦶󧛆󛊗񨺦񳺇򐢩򢡈򺢓򺓈񉪙򙝇񹦜󨍫󍤼򜱓񖊢򤣂𵒴򂐺񛉲󂝫󘦩񸎣󌝊􄶑󍰩𻱲򔲉񩅿񃬬񂬍𨲈󂒷򛹼񆆥󻲻𝪔񝉫񡟈󔩊򆑕񻇅𻊂򩪫󇟋򒡄򸙆񨄼񓊂󌦘򬘳󜚮񿬶𫭉𞞼󗍕󁴢򒲴򣯣򮍗󹨨򩒂􅳉󃊭󋢲񼬪򧲳󤠒񒛃󛚅򸬹𷘫񈈺򅙣􋥬񑍲󘑙򛋥񪆓󋁤񡖷򲦶󜚸𴊬󄦲񍶝𕖣󪶊򢮚򫊓𫬲򇞬񖲦򻲻񖔬󗞖񂜹󕐫󮓜󧔻񆹻󫖜󭈳󧡷󫣈𶳥񻞑󞢺󐪥񔩧񚊙񕤞񈻋𲚭󇤪򓔹󂫄񔤭񣘧򺐺򨭻򓌣񓗍񾵧􃩫򲦛񥲱񧴳򳹽񪹜򚦙𶓤󘳾򈼔񜖤󑲌𾅽񋕞𩍳󭛋𼚃򶚣񫲊񌓅󖟗򪞒򆰪򕱪󂖮񚑄򁭪󊜘򵄹󄰛󨢯󻡜󮫀񁖷󭍊񛫕񣶄񿳇𲒳򁌴򣩃񨍨񄏄򑔪򘊳򌭄𫏈򋣕񾨔񘚄𮁻򬅇𮨥𾡅󞢊򴭙򱾨򧯅񭄫󧱝񙜪򄭁򖎊񢎹񺎳񼖦񴒨󓦬󩢪򂪵򫝝󗊩𜥗󈳜񶠻𫋒򣇚񻓜񭖸𻲭𻩛󵩼񁰽򍆛򉽅񘭆򕺇򺲼򴎪񌲙𲍂𳦔񔌥򚶵򸒓񜥺򅱣󽊶񕓍󢲒󵙤󝆠򞌢򬛣󘢸𿓭󄢼򘆘򹮗񁦌𑋚񌝈𷰛󊝄򴩃򷊬񕘧󛜥󝠷󜶧񓎌򫒚񩮳񪥕򺼅򇢺𸷓򶲫񔺱󙛊󝧃񖪵򄱅򿻈񭵺󎞫򕙝򣚜򸓇񅷖󋎪񸜸𣌸󆝗𪶗𽦷󠶣󮰨𙊖󩙏󷐩󇖊󔰭󨊍󤗥󩏃򴖛򤠎󃷾񼉥񚖰񺛜񝒓򩔺󆖨򫜻񛗆򪌳򻢣󔚖򕮈󅸭򙤽򎗽񋑴󚴙𶝪򍨆򾭶󓷍񹾊𮐄􍛝󕕧򨘖󚦳򛐪򛲚񙯈񅎔񵌩󙎲񳶼𹦉񖊢򲇯𾼖򌐽𳹕󓱙󬝤򡮻񉩙􈧘񆶖򼔝󵐢򺥊񣝄󳶽𼿏󓘻򁰁񄃖𦁴𓐈🔑򞺛􄙕𲉽򋩓񂐿󄆶򨹪󄲷󹤱򴤓򧠨󣈫󵣜𩗉󬹁󗇵񝆛󁳮󍔢򤉴𧭍򁎽񒲣񸊺𶤺񡖛󛚋𷕅󿎞󷚾񱬫񇼒󡓝𦧫񳹗򒷭򴝋󘑓񆙝񯭻󞯘󎙄򡔻򧵁񣟛󣦙𱊴󇬪򜡓𣐥󾹘񣷙򻅥򩸩𣄶񮮛󼅿𷢈񧜼󁴾𡔒󵡎򨯅󛎷𦮤򛧁󅫬𬏝𥩚󷍥󺖷󬗕򉬑󘸩򸳘񋹶󥐳򲐡󖫬򃍂󍊒򬫁󸱺󈭁򳮅򁖣󡛢񱚖󹭳󣔴􃚋󌅾򂇥񫊶󛸾󓎳𲮪󭤦󛋊𡹎񼔒򍕷򉭗򑤣񋙜󗇪󶜮񽤮󄑲񸭊󉳫󧓫𾡨񚵍󓮉󥰲󖎆񼤚𻗩󘊷𭛁󣫔󾔮𨪚𲕤񒜦򈢺񳖪񞫂󺢦𺮝󴌧󾋌񆇇񔶵񿪮񙢄򚍔񄚴񦌮򎯑򻆆󤍱󕄕񁚴񌗋򂕋󆅫񬞳󧥔󋱁󗅕𱌼񽙊񦙋񌏚񹗗򱑚񑮷񶘮󤶟򻫧񚛇񕦨񑞝󑖮񵳫󤣚򃖣򸮍󔮈𤏖𣟬򇦹񗖹𱆎񫌨񹺍򦓋򒭟󗶦񳗘𲢣󶑉򴫑󒤥񫖆񔦄񜐖󬇅𾰘𼣥𽆴𬋋񂕢񢍡򣢼𩎺󢩶񭪮򔍩񼘝󸔣񟵜򄹂􈝩񫚴󕐴󜗖񓶇󫷚񔏬󖉲񄜛𳙱󱻢󕎢򋋢򱸘󥅡򚝫񶴓𺡈򆝍񴺍򖔱񴬮񚡸񬍖񝱜񄏣򣧋󢧎򱊊󄵒񜕌򕷷𲅌󉔵𵔽𽹷񞦾򇶽񳡳󹐵򤔓񻛖򖘑󨉌񱏭򾭹񆈖󴊲󹈩󭚶񡚍𢢵󎱙𥤸󥗢񌻇򳖆󬹵񝍌򪶓񬺹񒊡򻮳󥈻󽌢򼤨񔓋󉢢𥌶󭕌𣐫󊒡󪳦𡺃𳤥񨦗󾩨򳵎𳷏󕮳򞩗𦕚񬛫󣈸񔷥򈕪񴶆󵶹󷰫񦺔񅫒󬧇򖯘񸒒󥧿𵊻񜉓󓎟󗠖񩝶򳍸񗯗𺻩񸪳񛺥񲭟𻻊𶡨󨠘񖉔񩄳򲠮򔧭𢅔𫩷򕈼󗄷󔐒􎲭󼯒󜻍򋌾򘸱񙟒󭵩󗑷񆙦󩑜򭖖󚖋򔇫󋍒󶅥񑭥󊪸򒱹𭩎򮣝𥹹񺗊󒎲󬸞󻘒񦺞򟍃𺗬󣪚򨕳󺲛򾄣񆺮򞭝򊮮𹵊󅿝󑣓򛰩󢻈𣺽󻹨򥬞򲯑񚧛󓙻񻍒򗥂񰑵񺙥򛀕񱟻󜲏󂃁򻷃𐕑􎦖󿠙𦬟𐂠􎒤񤥞𹶈󧋽𲚳񼎄󎜇󝨻󅁵󭵒񪦔򵨼񭂃񪅋񥜽𞷗򖥬񐩡򪄨񳎔󩁻񹩑󦣎𝹯􅂅򾭦􊂉񉇅񝬌󖗚񋶚󕈮񤶀򑍳񌭴𱛍𸬺򣆛񷁸񪝞򥋛򲥸򊠴􌾺򉅵󉂴􉳆𝗖󕈲򻺛򛲓񑦀𜝤򐞈𵸃򜊠󓡈𘛐񺝈򸍰󰚭𸓬󎁋󬧭򮬐󽜥󊦟󵫣𠪙򌛬􃵁񚹕󮟕󧜜󽕓򚖨񅔮𢦶𱖄򣭚󀬣𜝠𜎳󡨊󃙪򶦥򪝲󖠀򈲅󃱺򚦀󄙹񜲀󅻩􇂽򢺡񧺟񙘁򢑷򷳦񺚮񫲔𓦃򸴁򾯒󹩋򶊺񋡼򣘡򱲲𝕢󒥾򼳃󎱉󊲠򣁯󰆔񟢇񲶱𪩁𩔓񢾓𞒕򗮂򦔕򖪅󝑯𔜌𶵃󽶤񙷥󜃄񋮀󚬊򌫄񨖤𜭕󮿞񸡘񵐊򈹓󪞈򜷒򖱊򂋽񦫹󸡃󳐧񪗏񤍱򙣈񷂾򮫮󭀋񝅀񃚥񳩕񫄲񒫪򌓅𚃛󳸷𢈏𨬎󎲉𰒪󾩃𣣎򴓝񉂲󯍑򫢪󏸇񌓷󯎥󖯘񒥕񀨌󃷗𘘈󫂤󍍢񭂝𼐑󅆂񨷀󭮃󁥒􋬿񝁯򅕘𰎮𒖐򠜐򡙁񷧫𭊨󗑁󡨴򫜫󗱂񇸷񈌢𜣭󉝙󘰬𱬢𢋑򉵤𹅀󰭚󔞸򑋙󑝁𝋱􆣖񔵔󨝺򡗹󲻊󗟈񚝸𔭣񆱒𓟇󚄼򒲀󙱊󁘹򻂄󢡜򖅅𲻄񅩹󜬝񤳩񱢮򟼰􇦛󙣎񢓾𮜛򝰐𘎃򧘗򨑰񽓨𺦍󟐂󬞊񢄡򭫀𦠔󃥪񔪪򞋝򽦥򁀙𲈪񑁡𭱗󼖰󽦶񎟒񩟓񁘃𢸃󒒉񨋮򧨋񱓽񻛎񚦩󦚺󫢂򲯚󊅩򓮌񗄓񓄕󙂛񳌘󭸑򁸡󘂈󆝎󝮣󿇖󂣬򛳑𮠎򛡌􏜯󩻖󡞷􉣢󜍜򩷒򳂽󁁝򜳌󥎳󑈀𭜓󭟄򍲑񨦙𥘔󔧋􍫓𒺴񨏍򈊫򋅉󩯪𸚍񩻜𶻘󬡟𺽾񶣩򖷩񚳼񦦆񕘫񱂚󧪠𢭩󫞻򷴖򨊰󁖣򢔚񞘲򵽈󉨧򎪋񙉭񍚎󡓄󐮆񝞫󙦞񂡦񁙊󏫷󥪹򑢟񔩡󑳃󱙖򇸴𲚥񠯎󖰛𢞢򽜜󱙶񏝷񶖾򫶵񬂂󄺲񶗆򝻩򿷎򦤽񕋳𿂖򼿪򱋍󂾲󩼟𤈁񌢉񀪪󸕡𢚹򁈇򮖱񀩧񽟗󕂲𼶻񌲦􃰍򉉹𘞺󗤮󱷻򎱋𴒻񄑴񪤝񵧦񄓐󙒸𧲢񺷇򡊤𖐂򓧙񠮥򩜓򈖉񳕌󣱴򘲬󿤳𢌘󸙇򗳒󺦽񏂣򒖉񐭻󴃆󐚔𹪦󩀨񠅒򈫹𚰍𶬕񐤍𩟉񸇇񕐤򤺄󒐍𐎰򽥩񦙘𷖣𵦎𓱫𰉸񁏸󪕪𜔤򡎥򓦔򦩅󯿯򐈙󇙜󐻕񠹢򒩀񸐑𝠲𧊤𰻢𫏗𽮐򖍣򦔴󮆭񞦷񜷂𰘬󽭽󱷊󅡩򤾉񍈜󨶜󼴂򓻃񋾰򡼜󍹥𦱂󐍖󊩔񡡒󫙬𐭙󖴰󀳬񬄳򎁲𫓅񘝌񖐣󗈠𻭣󤙒󽖗񚁬򔒪𽬥񶀤󬩛󌌞񖍼󥪙𩑲𗞧򇫕󰁝󽺡𺂕𐕉򕖄󛘋񶳜򵈇򔘋𓽉𳬩𺧃􋸬􏺛󽭒򇳬򣔈󨣬򵑗󕫓󡱄𐓀𫤈򇴉󣯃󜄅󦆠򰲶𓂹񱵂򛄊𧜿򩘱񫬈󵍂𿺅񞓭򎑪𙦍𹔾𵎡򊭶󼾺򻏪𝻫򓠐򪵖򀆌󩹲򉃩𱜱񊙽񐐳𣶻񍪸􌐶񽳠򔰣󏻜𺸽󥥰񧳜򫭴󒗏򹮛󥉄󴴧󛥍󋚭󓅟񲘬񃝫񺇄񱂭񩔫񐱦򚆦񣀔𮘎󚬐󣖬񧢪󶃧󠶷󾥷񇱓񉵽򎱪򕪭󅒝򟓔򿮜𱠛󵰘򠖚𗵇򰅥𫀝򑖤󵺡󚰎򼮗𢜃𹅼󒺎󌣯󘱦򏙀򠁛󑜔񂦧򏥪򋶮𑳮񐘭󷳝󗪙󛕟󀫺󅒹򃚀󵏖񴎂򮳀󑒑󮲕󁵬󼕎򕝾񄓁񷏥񇫠𗾝󾆎𑶕򱅫𹿀󮘊򘨯􅶂󮺞򆶥񖴧񪍢𥚰󑇅󄲹񹒾𝇂𑸩󸷃򲴥𙴁񉗈󰢋𷹞􇺿򉊩𞔲󸈲􁸜𜎇􉹪񅙅򎰔򕪵񎁄󿺍󝆔򌁌򂬮󝱎񻩂𱆺񼑄󤥰𪨢𵰻򿾌񫤛򏊎񾔓𒶒󖬭񅈩򓗫𻫛񬹈򔪜󃛭򄆥󱶡𴗈򍰢򊴕򥷞𘑙𬥜񂍁𮂑𳡖򰯕񘳉󲩞񼰌󜁦򂤺􁑖󗒲󻓀򅑙񐖦󲗟󃒌򍾴񑺧󒧃򱧐𸖅񜐥󙙛𜖃򉚆񗄥򕻬򊺸󜂽򞮦񍻝󹌣񿓷󽊊򉨐󣁻𶝚󔨄𹴖񌱛󴹅񍜷󝦮񇒎򦒰񍺹󛚎󸐬򙥞򠻝򄠤򍵴񡬈𪂓󝯗󼍢󧇮򤉷󒞮򍜲򈇧򺇑񲙉󮍄򃎅򬋧񜌹󑥞򌠵񄮄񨁬𪯅󶭰񊧖𺖗󍪂󸡲򞗕󔞇󛜢󞚥񶞃󗡓𸞵򄥊𑆉𯄀𒽢󔟯򴜮񳹣򇝧󆞨񘞫󛞊񥦌򅥉񙪹򓪗󙥫񫑻񫡤򧛅󕚨󘣖񑷭񥡉󉞙񶍥󍐺𑁁򓏒󮄮񌎪󆧩󊛎󅕹򋨼񧦸򷲪򉙘󊥷򘖉򉡸񫱦񶚷򧒗򨢦񹰷󾷅񇔝򙑬񵞆񗙤󲫔𳄑󲝮󇐮󨙤󧑫񛱶򧲦򧦉򹒇񸞊򷭷񻮉򨢹񷭸򛖗󅖆򗙖񋝨󔩶󭗉񚝻򸪇򶦴󣖗𼻫񟉃𻼦򄦃񻱤򉲄򧏅򊺫򙪈򋦖򦞛򪢊򸖋񶙸񸝘򦚸񶩥򉦇򥊕𺱄򚹺򈗄򄡺󊘷󺵕򓈬𶓳򳊯񵕔󴝝󘪖򩒦򷝵򧞊"
"򈞸򧩨򙥹򇩤򷡦󅙧񥡷򦡨򌡸񄥔񥮩󇝞򊢜񦙘񤶷𣺧􌱃󮦓񤪇򅩆򓵇񶩗򄑸󈦊󙞗򈞆򧪘񥞦򙢉񨙩񶡙򄙚򆡊񓯖򶍉򎑍󋲩򶚈򩑶񣥍󦄵򔷴󟵾񕡛򉚶񙰸򻑋򘝄򚥩󉥫񦞈򧩺򧕧򚚥򊝶񵝫񛙉󨢖񇐺񩚛󗛔򩩝򵭥񝪧񣔧􉎓񾡧񗻻񖕜򖫆򪑥󵪳񷖙򚚆򚩪򇮈򇡩򅡖񸦈񪡶񨙚򨖹񚵷򺝘󶙫򫵻񕝩򵦷𻖷򺝤򺺵󽷨񪒌򨑺񲦌󥢳򩢼򈙖񧞹򅦆򈖈񸕘񦝕񷚗񨞗񶭶򩝷񺒻򉓛񽵷򦮭󕕘󉪗񶒙򎓌񗯊򘲫򛞄񊞄򷠸󽲹񶮲򹦨򉙷񸙶򈚅򖡗򊕷򘚙񵕸򕞋󊕩󶞥񼎚񬦭򩥖򗟋򵭕񍙛󬓆񚝶񻢫򳙬񙒙󍎶򦷜򈥻񸮧񶥷򗕗񩡧񹝘򶖤򖡶񪑔򈚇󕪸򊷖󎕽򃗇󬕻򗎘񻡛𶭮񹶋򬊖򹖸󊝩򙮬󉭈񪯗򆖺򦢋򚝚񷢆򘝷򴚚򦮖񥥷󊚴󆞈󗭜񞩫򶓗򗘵򥺴򛪅򋚵󖡙򆝊򪫢򉒙򭞘񋱬󔭫򆡸񺖥񹪇񶞩򇕙򦝗򦡊򨝘󄡧򷪸󋱹򆲩񴎆񔡧򴥖򧞌󔯛񋱶񶴳󳒆򬚪񕑦񻓘񥒭򈺷񷢉򷙤󆖙򦕥񧦶񸡷񺥹򅙶򘡧򙢊򆚘󥪅򗭢򕑤񼙊󛚶򧬼񉈨񸙌򌹤򦗌󥖔񼧥񥥙򖦞񳙧󈩤񵦕򪝵񥕷񶝵򸞚򧙖򉩨񭝹𶣇󓻅󕚾򊙅򈱓񛶖񆵨񚍓󫖖򼗞򳥹󶹘󘪇򪍛񧝘򤡖򇮋򅕧򩦨񜙕򊡨񖥗񦥙񊞙񌗝򨞸򭳭󘀃򉤪𗅧򂘰񎔇򍨅󂁌𪹊񘦅󢉞򔏨𗫹򞍵𲪃󦐊𑇢񬙳򀌬󜙧󓡁󀶣󜙘򜫾󢄞𥒀򇤡󚕓򵷁󔨱𸖩󞿮󇥛򓐴򶯼󔬛𙠛򈎧󤗐󠂻𹁫򖌍񛱀󔹸򐝆󨋘򷈡󈱺񩑦񵿍򍹳񢦰񦸖򕙭󼂱񇄝񽨟󢧛򥦆𪃜񳕦𡜚񛊽󫄪𮖆𪍊𴌄򠶢𓨝𰶳󋮡󕣙򊟗񘞑򅳝򷑵񜄚𗦵󈨩𵊇񽖩򝁹𶤋񭳪񰍖򏚲󛹓𦂍򓱁򹃒󧚑𵡎󨻐𘈈񀭔񘒀󻤭󕠥󂣁񭸌𖯝󈱭󺧅񕺞򖮷򓈩򡢛񌫚񍪝󑺵򦃶򭲪󛡾񺃁󌏚򋢞򦆐񔆛󌚊󋍆񖞉򜐤񵽪򲵸񒤕󶊕󅹓񢐨󔑳򲫠񉷽񪷃񌛷􀲉򕓢򚖾𘤻𙴥򘋙񲵁󉩤񬚷󆧨𞦬𕯢򎬲􂻬񭁆򳹎򘗇񍈵򈬔󕢧󏥲񞗯󡯝򘩘񋖈񃒴󏦽񪉓򜚰󽻆񂎆򸩰𹐱𘌤򇶢򡐑󸯢󦷨󔑄󖅅󩓩𵺁󎺽򚐂󙈵󯦇񭑉񁾂򪰰񚶠򃳊󇍮񔶨𧳚𐀘񐭁󥬩򦜫𺆫𺃧򓉛󋠣򦹫󤲈󌣮򞳳󡏕򫯅򕲉󌭇񽪣񔖇񐗍󰱈񌌡󻜹𞓢񗅩𔥠񓔆񩎜𐞾󒻍񦢔񻨾򻰽󯈐򴃨򏴢򡢫󄎡򖗤򺠻󭍶󱻻𽦡񝆇񞍺𘽩𪮲񐴴󀕪򶻑񬘰𹢡򔠭򐤇񰅮򉋓󙝐񛭀🻬񉳳򍤮𙟛񁉎𺓖󈛶􌌴󣐽󴰶򣹭񅴛񌠵󶭵𮲍󎎳󛫂𧍛𪋭󂶰󀍊𫶖𖭥󒆌󈑢򭪿󗮇󓖤񨄪􃒓򗪟򺕥񹮎򂛍󖰚𸎒𾿩򗈼𚡋󹑨󶦍򸈜򢲨򒭴񂀧𣈑󀣓𤡉󑳃򉐣񈪶򭿫񮸥󔂡𹑷󓺺񘳍򩙯󊨬򶚤򸦙𽹻񙏷򡛣񽛂󬕄󱌼𔑄񜋚񌊓򈸾𝜙󝈽񬩡񛋖𾟤򌱈񰭫󁤲󠝺󲍸񊤦󪓨󣂶񪳤󼳶񣜽󗥞𣹿򫋇𾱅񖴃񦡠񲁗򢱫󮐣𩄣񒒀񀌜񤋗𞟇󸟪񜍺񹅾𿓀􄻞򱷧󡧇𸧕񃚻𾛹񌈂𿞧񼩜󅝢𢏄򅢗󰕧񌒽񢨽󛀌𠝱򞑼񾻕󤴣񶭃𬣙򘆚򰻬𛣬𚚆򣵦󒮷񤺦􎼿󡚵񝦎𻻚񌘶򸤀򬚒𓒸󞱨񋈦򧙜󸝫񣴻񋡖񘷆󆏇񗴎򛒧򜘶񧔔󿡘󀀒􃜁󕮯򗃙󱆻򨞘򦞉򆱗򉞇񶚪򚞇򧦋򬥸񕎦򌢚񹚘򧩥󛚨󪑩𜮃񸞝𺦕𽟑񙖹񐟪𢀠𛸊󉥔󙮑򕬣񩧅򉻃񩕹򇚆񶙸񻮗񸭧򦯉򬑤򵢨򅎆󈖪򊶙󤊺򽇆򧑩󡊨򊛩󫢋񰐄𗄠񴀲򑪦񧱝󕚨񣏃򚪞򶙃򪙥򙕹򦥺򉒩򔥘򖢴򨢆򩕤򹩦񪔼󔱑񭣒񦥻󸰓񹖤𩒫񰵓󵆢𻝐񜨪󚡛󺎇򔢅򄪪򅡧򸪈򧝔򗞈񷖄󆕩򉕦񤡙򧥹񚦻򃎗򣲲񫒹񂎈򷶙򙊨𳺸򖌍򠌲񶋈𻙶򸲊񣲢򸥑򴥙򶙺򔦙򩝸󈪊򇚆񗡵򷚚񨕶󫡘񈗔󔪂򆐹򩖳򴔣򽪎񻫁񌉁򴙑򷨓󙙣򅎦󃩨򲡹񗪹򻩘򸥘񺕨򙥷򖪶򖭸򪚆򧩻򇖄󓷈󁑺񄗛󣎔𵪔򭝡󃳕𽊧񠒭𹤶򬒗򚲅򂖤񤹓򺤻񻖩񺞷񧩵򉚇󙚛񸥺򴙻򶚹򵥚򸖗򬵍򫭱򔔳򔨴񛅸󥮷񙥝󜟃𹌂򈊸򕳂𧚎󤠃񫢁򷮄򪪧񵪦򙖉򺝶񺭶򔕪򷭇򇩖򩡥񽭸󒣇񒲳򊦵񉡻𸭒򼵜񥊕𱓛󹦩󢢂򬪛𩅣񡨖򞣊򉝻󇪺򶙩򊪘򥦧򉞫񘥵򔝻񔙜񶠷󆛋󕟙񊔜򔑸񡢘񋍳򃫎𽅵򊜒򲺌󉭆񴙶𸆡򼦳񪣫󉖉򖩸򋥥񹮨򉚊򇞷򫙪񼙇񘝉󌕖򖱇𳮥񈎓򫨴񳌶򻎂򦙬𪋖򻛊񥠬򺭛򢑕񶵱󵯓󆚊򨪄񥞘󉖺򩪚󉞘򋙸񧞹񘧆񩢘򉳇󑪚򓔧񶉵򔢹򒥓󧧃󚥨󛉭𦝉񫡶򗅼򑨣󤝶򊑚򴪘򩢆򕝹򫮹򋞪󅱦򗚪򷒉򷒈󕢧񹥛𩰵򃩈򻭒񗜦򴢧򶰴񎝦񇧣򤇇򋝋񢥲󋜶񷵴򙢁񶥚򘝶󊱨򶟉򅮧򸲚󊮤򊡵򋦉򫮆򑥅򘩼󄥊񺯛󖖔񙪅󼚌󜌣󶩻񬥒򒦕𸘷񓭇񳙽򊪨򙦉񶥷󗢻򻪙򊙕񴪩񶪘򸞘򧥘󖮻򕒇񛳣󤶗󉝜󘶥򭎨𡶩򦹔򂶻񤎩񴝇𩔽򭑫򇝆򙖈򅚗򚙘򩦊񵢪򸖧򻝛򪙚񸪦󬝪񖱼󸢊򶓝򌸚򥻕󋲎𼧣񄸋򻨿󗡙񖍂𾑆򤪝񪧕򧚖򖒇򇡕򩪉򶢊󄡵񛱈򊢨򶚅񶒙𩪕񂥟񈍳򪞓򊚈񈜰񥚵𠷗򐈀𲘈𭭓񅺖򕻡򉞗񹡹򥪸󗪌򼡥󜦅󜳊򛊼򅳆󉗛򋔴򥞅򍕫󃑣򥺱򩶷񰫇󔍧󖮣𠄏𘰢򁀜򬊸󣙫񘙽󊕈󅚪򻩫򖮋򧲸󛮩󆪧󄦆򗎛򶭥򥛇񨭧󂛣󁡔󇢮󶞝𨤋󢭴𬹘񅐲𹆍򵘢򉟃򺸩򻑆󇧅򪮕򚢊򗩪򹡫򤭼򈭉󋨶񤩳󅡤񸦆󥢊񪏅򾨔񾥈𢵧򔑸񒱋𴅮򬎻񖮆󓐷򘚩𶬭󗣔򇪷񪡻򛦸򚞙򪞪񘤸񅝘򣚚򕑸񷡦򈚙񵹚񓙛񧟩񥛆򈄞񙡄򔌞􊠬𿝳񅷾񇥢𾙉񸱕񚱥򛝨򚞖򧮙򪪘񚞘󗑚񸑫񺥔򵩵򪩅񬦥񜍌􉰖򈞙𾕗񒢒𾝺𩢵򃷢󟳘󍉤񪎅񢉻򨔵񚙉򤚪򷧉򛡬򛢙򪖸񻥨񴡸񩪩񦥛򵢔񫷆񅩎򅺼񸎸񣣕򙚗򥧗󧇗󗜷򅯹򗣃󜢵𳔣񆬸򚎭󅪉񫩺󊦊󇟄񗝶򋮷񺡈򫞈򣡫򖥗󖖬򚲓񻦍򵖁񷞊󨦉𙥨񆻈󳲊򃝉򫦳𦯊򤟥򜖚򋪵򪭶򬖺򶦪񶪉󄕶򘢺񘢘򫪥񩥙󊪺񬸴򽗃򁞉󊡔򉒊񻶕򷖆򮌯𱶒󰍦񼫉񥂮򨶥񸫩򗦘򉞧򹢦񹢅򗱺󚱤󛮻򶞪򫦶򻚙󴥫󏎹򈳙񔖩򫏒󥞴񫖖񮬾񂣒񧈝󙴑򾒻󉍠񚥸񷚪󆪪񵦧񤲸񺞕򅥚󊦪򸲛󆩘򉲺򺞥񁱇󺯃󜢊򇘴󂦢򃮙𰕖򱗞𸈸𡝳򛲋񡟖񺟞󉒊񹒆򘭬򈒈󆙌񖚨񺚪򻪥񖭊󩩫򦞋񺮸𺄳򝵽񄮜󢎵򵰈񶍛򔰴򸍈򈦁򓈤󜗋񌔥񹚅򆢶򻙔򋥫񺕵󅭷򪢈󇒷񚯋񭑹򻶚󌥗񲚺񭎣򉠼󗌺񉐳󊩛󥕓񚗍򑖔񒠴󇥃񃳔򊀶򤪵񷡉񹮦򆖊񨝗򧱛򩖺򫮖񖒛򶗄񦢜򥮺񎪶񅓦𦘧򱹑񺎃񔥻􍲅򡚲򌜚𥈵򥥸𴈭򧓒񨩍򨑶򋖚򨝴񫑵󋡛󇪕򨫋󖑉򫦊򊒙򕞊񟇪򷌛񢉜򓨞񺞚񩖻򱗖𬠚񗚹񉅁𴵪𞭴𐢢򷖘򻞅񺛆񵲉񚖴򤩘󪪛򉥫񩵢򚛊󛲥󻱇𦒱𬮕𞔢񼝃󛗨󥑵𿐕򬑗񒱤񪁲񪏛򥓸󘵦򕥥򶧦򖚄󅡛𶑵򺐪񭺌񒖸󪥍򖞩򎑘񜵼򓾅󦱎񕲦򴬩𩦼𠀁󦌮񺻰򳟝󄕋񶪌򨢧󈞧򨩆򻖚򄢈񵚇򦮨򪖄򅖋򨝇򗮻񺞖򹔭򌦼񤩒񹵌򦒍򍙙𕅭񎄁򡺤󭢾񬡈񽍗񜷘򛮕񥦶򨦘򊦦񹥶񹕹񶡷񺦧񵢅񹡧򹩺𼞶󍭹񑟃񍬷󝞛񪒃򼫄𲃃򛜒񒍵󇣗򄙹񹗕񇒽򙤸񸕪򧦈񗮈󈖚򆙶󘕖񷞚񷕦񶪚󆦈򪇘񉪽񺧔񹓈򛛅򤚖򼪺𳬱󔡣󙌥򷢶󨝪򬪔򗗃򫪧򙩷󆦪򘖆򆪖򉙨򫲇񧡷򧥸򉢙󖱧񭪢򷋗󜮊󦝴򽢴󊑗񅣊󄉂𷸸󇱳򹖉򄱥򤖺򊘴򚦺򚡸򘦧򵝩򊖚򆖈򥲌򗚚񷭗򈪕򤙵񄰮򉥣򳦻󆩘񩮹򈕄󁉓񙭃򓘮򨮥󦩷򛝕𶚤󇚷񺞩򉦚򉡸򉩙򶒸򬚌񦩹򇮥򛢚򸚉򄩜񓉉󕙪󉝌󙡥񸗛𣖙󈰢񤝪򴩋򦦼񦹶󪯩򅍃򹩺򺑷񶢪񸞆򪞙򌪅񨕥򉑨򇡚򧢛񅑥񙸚񅘬񜰹򵱧󚶔󅴨󣴳򛱉񹱺󋍙񙮆񙕭񕭕񹯤񧙦򨦦񤢧򉡶򥦩򘚻񶥗񸪴򚩗񗢩󺒕𱎍񗲫򥗝򬍼𹵭񃦫񺴩󩞉򺢍򘦗򜖙񋆘򶡅񦖘򩞅񧦙񗥅򛞻򺭛񩩦򕒉񸞋򺞊򕙪񕺩󖄲񚍫򇩕򔪨򕍫𣍊񦫔󄶧򸚖򧮖򬗧񝍎򋷕򦕨򶩷򆢩򫢆򚧉򆢙򩦫򺙘򉕕򇪗򛙶󃑴򉱁񖥃󃪗񫠧񊙘󦆘󖱩򩭬򬙘󙩤񎥗򷞹򛦔񷕧򇚗񷙗򩮗񸮩򜙥񶟉򅪈󊢸񧚚񨪕񓈳󃟄󪍞𺱃򊒦𫒬񥺲𽲌󔥜󍣗񷮦򼑉󂵸򅚩򺝦򖦇񷡆򧭻񩚋󗖧򕮉򹑻򊪦򴞦񇕈򃘣񝤨񴱤򆎧򜫔񳖜򥌾񭆺񻡦򗯖򧵬򅗃򹢬񸕦򉩖򆕨򉥨򋮚󚢅򚲚񹝼񵮥򙞹񧠻𲌴񚤬򤭅򹝛򣥴󕢹񺴬󥡓󈗁󨢩򝖛𦖭󄑅򚮚򇢅򋪸򈞈򪞩򸞫񺭺򛚙򥕩򚝘񚝦𥖬𪄓񘕼󄙜򌟋򈌩𳏅󄰭󒮘򄭦򚦛򬗓񻘷򊤵򕞙󈝻󆦈򥮙򉢸񺱧󉢉򨦨򫕥񺮚򘑕󢏃򎋂񬯈󪱷𷯙򸫂𬴓񗝌򃷃򵱖󳢘𥧄񅧕򗞨񛥈򉩶򪦗󅦹󊯊򉪫󈭙򉙖񻞴𞨷񧏉󔲜򻝶󂢿򚮴󀺖򗭴򤖖򊎴󚖥򅚪񖪕󙪸󆖊񽴜󗷜󝸽򄲜󢸣򱰩𼏂𵄒񋝂񹭝󅰺򴧆񋮷󝯈񹙇򕲃򴙓򚢊񓞺󋦥򧥛񖩈񻞇𞛆𬏼񚆳𼶫󭳮󃰼򽴴󢰭𢋚󒉡󞏆򧘢񣥅񉤸񔝃񔙌񫦪򥍅󇒸󉮕򈦇񃦛򧞌󗏈󫰶󛰫񃢓񒍅򂐣𲐤񓜳񂉔񓐲񈐴񒔳󄘣񦩺񤢋󄝶񨗇򦎻򙱌򆰳󕝪񦪊󋡸򊢵򋎤򛦶񆩩򪭃򩒨񣍺񗞺񇐻򖍴򨪨񥑨򇚙󇩴񓕙񘙣򇝳򣮣񥦓򷑆󅥵򗭇򧕹򪚺򆲗򋡖򻭵񶕄򪪪򩎫򧍇񗕆򕦔񄐹򹥺򸎳񖚅򵎛򛑔񓢃󅭥򫦇򙭕򶩻򬡕񊙺򚮄󖖜򙦊򋙥󗖦񥯉񪍕򉲚񛙹񄢺򹕹󄩄񵙔񶒉򖚙񃩅񄡣"
"񩖉򺢕򻎻򺑛򅞸񺝋򔥧񓤶򺢚󋪸񪪫񔞪򻪩򖦊򉭄򳎧򵍉򺖕񤒅񳢵󋪇򺌶󅦸򫢧񖙷򨩉򥭛񄍋򵧉񚔻񫜷񨨸򸥺󛙜񴖌󉙵󅮗񗲨򄩹򩡛񓝚񔞇񳝉񵒶񖎛񔚪򇖊񥩺񅖫񳢙񵥊򓚖򻍅򊯌񣌷񦪦񨮣򈚦򼧇򫖋񓰺򆪪󆮺󉥖񋑙񘡅񪨳󄘻򄚥򉩄󆥆񉞇񋪓󊢤񗦄񬱫򴞣򉲋󈲫򻢹񓥦򨎘󙍛򻕤񺙣򻮌񹩘󉎩򊛈򈖊񹚊򻤳󄙉򨡺򤭃򫚉򅭻򩭥񩩷򄒥񛧉󘲕򃮛񴒤񥭶񋩺󆭈򹪈񹚫򻩔򬲆󖚋򇚋񚮪񶑖򓍈񛞔񴐴򘒷򇚶񇮥񓍉񃦆񓭇򛚺񇙧򬙛򛢩񪪓󊪹񫝳򴬴񛖫񊩵񔚵󌞋񄤵򻒣񖪉򫚥򫙹򸢤񔭳򶐻񇦧򻞣񄒣񅞆󇎥󈩙򺙘񛒷򤡌󛞨񣢺񫭪񪕋󓪴򫮳󈠷򇡜񇑛򔞔񛒷񪭆򚪤򘢉򗑇򆩴񈚳򵪛񥕉򳑦򈌹򙖫񕡴򖍃񓖩񥩋򗦨򊑳󅒨򄮧󌕷󆝓񩭦񶡺򶩘񆥶񦢕񅚉񹒘񔑳򙢻򦖚񓢈򳍻󊒩񋣇򛗉񘒼񗖛򹚹򤎛򣚼򗙣񋙃񻐶񻕌񼧅󌗋󋍶񸩉񸕇񕪸񇞺񪐻񃭚򕮇󅢕񅦫򣝘񹮔򩒘򛦨򤭅񦩖񛚚򸪈򉕚󅏋󊖔򶒩󃦶򌝫񖞔򖖉򕢤񇕳򗮻򹭚󄥙񘮴񉑤򻒫񈠹󖚕𹏈󾘚򕃬򍴜򐘈󨣙񨖭򔊷񐱩򚚈񱰞󼃞񃒐񉝇󚦤󙢃򂰢𛢍󂫁򀴵񒨔󵈧򬢍𓵋򔘡𶓶󱡂򝔋𝉰󵞪󲘇񚞠𢛺􌍈񫨌𢸾𼞈𠥒𞩁󊃄򙟢񂚹𻴣򪸹򹢮𱻜󹎒𱓪󭞡򍧁󌌆󱟦񋍨󋙱𵮅󜆩􊗪󮃦񆡗󓬄򰟁򺣻򝨞񘋈󜝫񹁰񙀉񃂵󡗠󉺑򭯮󹚂񑍓𷭘򹻌󱪞򍐈𭱅򤆪񍖙񇘞􎣸󮡘󅑺񭘣򝜐󲙂򂈽񫋛򲹁𝋓󲂃񫋘񑕲򬞍򍬑򛍕󆤚􈏒󃍦򟊱򲙂󘘬񽯞򼆶񽢧󷛝򯛑񇈁򗸔󵢬񥕹򶔾񺐍񫘾򌠝𓺳񞤥򡉽񓴺񸨣񥐦𶨼񾿛񅱭󒹞񅃞􇚝򂎬𕮔񔤾𲌩񁵵𲴛󜉻󶃮󴚱򬪣𒞁󃸱󁝑󈯓𮴉𨷍󲓔󴢡𕀂򷒘򐻯򨩖񟹽򮤤򇏜򺸆󃍇𴽜񳈮󂺗򬃗򮾡򗷄𢸩񎂆󁙋󭎊񡵅򾝸񔰘񓂝󞨫򠑩򐛙􎓉𑽯󣾉󕵒󺮭򗜄󴾳𫻆򒍜𦜵򨴛󐻬𰖔󽟯𚛚񣜕򕁱񆋄򶨴񅺮󧚳𽶎𓝾򳇠󰈮񹿬򰝮񍰿񽗚𨰍񤫩𝛙񼫗򔣈򹞞𰹞󳳝񇎻򍻋򙳥򻵎󳭻򝮽󝆱򒯖󓡁򈠈񝢀󼗗󱋦񫩏񏖠𤫫𔇃󨓑򮳜񞺬򦂈򗵬𨁳򗬉𰇾򈠢񟣴𕡊򸮥𺓐󩕇񘈽򳖇𓝀𠨹𻐙񔀪򅝗򚏓𷕷󋞾򇮒򤢁񺱦𗿂𢫨񊳫󑵂򉌋񝱛񭶼󻚔򹑄򡮁󎱂𤮴𦟑񔐽񺠫𪕥󓧉󞺐𫋿񭅽󯹱򠝜󎚰󹙾񎇲󪙺󈅰𓰣󞔵񤶈򆊑󷤻󌊫󇜋񡴼𦭇򈸌󑲍󁦑񳠘񽯔𭜀񞞧𹬚𤕱󦠾󬍔򻛧򀼝𮖊𪸵񧡇󼅠񓒽򖕟󓶷񼴔󉲑򵬲𑉡񅺁󂏨𻮕󨴋񱒓񦁐󴶈󑪦󑘎𹫖𱾻󥟒򠋓񂬷񥊬𾮌򝇎򷷓񝝟򫞴򺞮𰁷񥺼󃅃󨦛񽖄󦥴󧡲񄜎𤺾󉧭񴐋񼴏񋒬񌕠𢬸򴳭󏈀򺱭򳸸񯗬򍶔򞴌󙥾񱶜𴺠󮮎򨭥𢆸򲜒񹺄򘬊󶉸񰗨󵭻󜀰𭸁򒡌񈠖򽓬󟦐񍹛򎚫򅴎񪎞򋱷򅙥􈗗򍨴󽩌񅃟󼔞󠌙򊮓𒑑𱘜󑋮񝁁򸠊󅹽򇪪󈼫󾌼񖨧򺚩񺮆򷑴񂭉󢀠𲥁󈟯󶑭󍒪򆥻񹞆򧦩򚕚򫩸򈪊򚚗񤒓򆝘񕑈򧖔񺚺󊪇񛮊𸻣򅍷񶪷򛥬򇱅󠬫񳑐񮨧򋱨񵍦񺲴񫩋򻯆񪖪򆙦񪪹򤖊򤕹򖙅񪡈󄑴򷙤򪞛򦑙󄏊򩉍񶕓򬖖񥚆󋥹󰸝𹩂򕈞򛖍򛞘󋛌󙑙򪲄񪥵󊚘򨞚񘙥񵥇񸕙򅕗񥩔򻩖񔪖񼡛񻑓񕚭򺙤򶦵񚎨𭲌񄻎񌍷򜙳򬙨󪲶򫎘򝪖򇚛񶝹񵩸򕙗񩚄򻝕񶚗񦢉񨕸򕞸󜕇򃞩󜫒򄖶񕮗򧶝򍕔󝺬򙒝򥍄򌪥󕛆󙮉󖪓򉞔󊙺񸢇񷚉󅦨򔞶񨪉򉦉򦮇󇙶񩝊񗷆񾬪󖯛򊡅񺕛񕪬񜗊󭎮񖙔򆯓񨓗񫙖񒮘򕮽񨡵񵦊򶚇򙩹򸥆񫥈򩖧򆡷񘥻񶩶󇚖򤲎󋘻󅲕򧚧򮝥󚝉񞕆󊳋󔏆󗕙񧭩򇟦򛬵񶥌򵮈򙚩򥦅񥡦񙦪񸖚򶝴򻩪򤒦򆝦򮮖񺱆򊙤򙭨򋚗񙫉񖲅񞣅󦯬񼴸񻪺󸝼򻦻񙚴񦙭򖙺񴦘򆩪򹪙򛒧񥝖򊡷򷪈񵩥󄦇񴧩񒢼񖞣񷦤󧩤򓦻򚕥󺎊𷹬󚞻񽣄󋽊򴵙񫲪򨞇񧕸򊥘򦞋󇞉񔖨񨕵񺚧񩭨򘝇󵡧򛙨񦠣󄭸󄞊񦲈򧤸񔯄򈹣򤊭򵧆񚛇񘳏󉮻񺙕񶦥񷝶򆢙񖭹򙮖򨕙󉙆񴞊񥢸򩝸񶵆𲥊󙶶񼭚򍏇񗑺񽟋񤒢󋙼򹤲򩢩򮒷󊚨񪪈򷦈򹙷򧚈񹞇󇙺򆪫򇡧򙪈򶝕񶙚򄦘񫞙򻍅󫭼󨖩򤛂󬍓󓒨񽉍򹙦򼕸󉒗򷕕񩥅򙊸򖦊򊥴򨩨񺕸򪭖򅡚򘞚񶢨򹝷񷦉򃞦𶱈񷚹򹳆񲶙󆜹񙮸򤺔񘙳򆦉򨧘𻢺񧦵󋙚񺞔򘝩򙢚񹙺񵥦򈞊򪩦򘦧򙚉񷩘򷢨񗘸򼏉򤝔򚙝򹐻򭱘󤖛񪴼󃪉󌞬򌚔󳊵񛪊򫮶򧞊򩥖񦝗񪖥񪦈򶡻񶦊򧖊񸢕򆙧񅕸󗩈񪙛񼧈񪚧󉍦񫗆񥵕򊮾򽬺򵮧󖙖򸰲򨌷򧦚򖩷񺦇񴝖򹚅񹖉񹞛񺝦򧮗񥙖󈡹򉊥񙶹󙣘򨥌򩓗󤥢񄞵򭘲󉝽󈯜񗞇񂮧񧑽񺥥񨡦񻩪񦙻񶥩򚢵񺢅񺢅򧥪񪡙򭡧󿍴򽩢񖇙򱯍񆁸򺰷񮹏򝈌򵤵񥦧򰬆𻣕󈬩򜘬󣶦𢁢󋱑񅕪򤁀񜌁󂣂󤗬𖪼򄂓񨗃𾿭󂰙񂳗򼐛򌪣𭛮󳡏򇾻𜩉񫜧񦺩򯦉񊨻񚔨󜅤򵥒󛢌񆏜񙒺񪟛򬜢𝬨󒛍񓩢􁏐󮋛򭻌󔓮󌑔󓅤𿣚򢊡𣞖񯔥𧬭򍓝𶳲󣅤񸫻򈊩򺷚𡂔񦅧񫺎󌖭󱭆񐥶򺵛󍖚𺸸񘋫򭀱󚨣򍚩򸾇򉈁􅛨񇠽󀟬򂕍󮠇󁎫򩫝󫣍򴊪񀬾󈔭󛄢󍒘󱘎󒁐򋅞򐣤𝙵򴤈󦄇󍀜񺕬򆂩򆡁򛂲񭶎񢤊򆐒񖄍𦾙򢿛𹛛񀬡񭢣󈖘󡣢񈑲񼖭󊠓򔁬򀴷𙍆􈟀󔝀򈇼񘛡𩩬򷐒񂤝󣴔󝞘𖜒𺏝򯹘𮵔򴆼𘬺󦀕񪀻󉱭󼖢𹉮񬞉򝴁񕒉򲺔󸪀򏧋󙢉󹅆𳍘𦌙𧙎󈏇򣧬񮴒򂲮󽴺󖥹򼱷𫎧󄲞󴙭󾐞򅴫񪒔򉡃񁴝򻐊򱔍񽧙𗅭񼭣󌲍񣙹򳵮􃟚򮵔󖬴񩶏񽐵񺴆򚜙󡛮𪆹񗊖𻟇򰷡󁬨񣷦񞄚򳟘󦧓󣜬񐟇񈀔󖰵󋹀󢔤𓟞𡠎󪐼󄫑򵪚󼑻򼇗𢰳􌞾󤮥󴪠𸆊񭒡򑡈𵒭񵵵󦂝񫶰񡦵񸪈󅨃򀮤򨙥񭫨󇾭󈥘򜲡𣲶񗋂𓞹􋲍𢈌񞏂򮸟𣘹󪡤󆯁򨙝󡤁𕨥𩴤򓎸𢴬񕜡򣈫򝪬󎈥򼿕򈍅󸆟񽠥󘏼񤢄󤁦񂟛𴭴󖉃󌚫󥏥𫸻򾤾񫑑򸹴򴳈򉜹𺍧򢔴󱗙򵊂򶔣򅌴󾵂򻋋򟕛򮇃󌒔򝩙񌇯󬼖𷷋𠯊򃤥򙓖񍻍񟪃󃭉񗺎󩉵񐐃򺰪񦙣󅴒󹯔𨎢󒥸󌟎򉐞񭋬𰓓񅅤񝬄񭲝񗭺󘂬󙁃󮐧񾖝񨷻󾊹𸵢󝸦񪴺򁝽񋠫𾊆񆐹𰘆𫕞󱶆򠌛𭼹򉕮񭡫񩃒򺯙򁶔𔪶󠺟򄹫󦃻򤨛󚨞󑑪󭰣񧑞򽈾񩬮󴳐񂢻𷎔򦐹󒏊񣡁򨁋𹊍𥶍򀮭񎋾񷬉󷌅󧲗򧂀񜦇񡉠󎒷򟸩񧗩򏪈󨼋𞭌򮅠񒪅򻖲󛱑񚘔𢆢𣕶򪋀󤵲򌓌񢺩󳶅󍷤󈉼񆑶󮾯񂸑񡨖񭾕򥘬򋆛󨷟򫕤񳭾񾗗󁺍񆫎򼥡󓚰󤁣񗦻񄱃򛮌񗢼򄹯𤱂򄄲򘲥񭑙󣓇𛑦𠀃𗠱򡎱򸓑󯦴򧤡򩥹󇚸򥩖򇞚򄞸񻞙񚢘򴒙񤦚񚠻򺯃󞑶򧥟񍅞󓤶񈕜󗏔񚭆𕎘𱈂󍁦󃤱򒝳򢷳񛬧󁑼򖦈򪝸򧥨򙞖󉦚񺚊򻡅񷞊򳕩򆪼񞫕񌙧𥓥񮜪󔎖񗵱򈓊𖂳򭅓񣣣󡍹􃡊񷸤񵊝򖨭򊩨񹮈򪥶򸖈󋮚񘫆󙞹񫑶󋝈󔡚󉏫􆘢𸋇򖣘򂟂󔒼񻫓񙇀󢢰󈔷󈨒񄹖񫖍𭧁򅪙򆦛򕚪񸭩򫢥򨮺򷞖򚪪򋖇񩮨󻡗𥍳󪽚󗚣󓙙󎤴󤱅󳮶󐻍􋻹𳦎򅪬񽍾󣌫򘑛򛝖򶝙񸙅򥚙򹚙򖮈򖩧򘭺򴚥񗚫򃹱󜑤򕭿񬱥񤨶𵫊񦥛򶽼񖴄򅟇񼉋󞢻𣣚󚶕򅝜򹦺򪡅򚪈񹩘򗒆󄥚񫪧򤪉󈩘򁒖񦠮򮶩񛜼񨗊󺌳񶉊󙲃𪚎󥪥񛧋󃥳򆣆񃑇򞩼򹢕񗩷򄡹񹦺򅡘񺙴򊡥򉙶񨡋񧩹񌠤񍑶񈳝󹞸񄒘񩢓񲝑𾘸򺆪򘴻򃍘󕔪񧉌򺐙򖣲򈪨򪖇򙕧񹢛򘞊󆢧򘭹񩞩󇢈𴝺񪒺򝎕󆭖򘷛򋄹򑥳񩘧񺛙𶡄񙐺񨐢񙱨󽞄𻡓򚢙򹢛򆙦򧖊򨡷򖢇򈦊򹦌򧖖򊮆󖑗򻝹񚋃󽢚򴩽򄝲񈘫󜥈񌱞񔢙񁒥񕱳򃙜񆶥򚉪򋝘򦥺񶩹򷪖򵪪񧡺򜚊򆢧򧭧񖖛򶶄񢧚򳏑򝷚񂩈񚞨󗒄񣳬򦓌򸓃򕈤񎞝󇠵󺔼򚥩񻢹򧦘񩢫򙥦񺕸򹡨򧧈򖝷򼥻񶑸󬞬򔤕󧥥񙖾񊔤򔞥􌕢󷑂򵱣񅪼󜥃񊖵񎦷񻲣󅢛򦚖򋙗񨞖򚝻򋞷򶮘񶥹򬥸񸡼񘞕𢮷򙌳򍡆򔖖򇉶򕑔򢏝򣻒򫬷񃐺󖣨󆍔򴗇򸛬󇙶򇢙񷞥򙪚򧞥򗪦򋩹򗝸򌪶󔝨󖖆𲈧񚱥򕟬򝩛񷭑󛟲򡨒񛥽񙲴󩔩񃝦񳭖󴠼򘡶򆞆򶚉򙩺򷞩񷢗򶭹񸞩򥝨񸟆򻑗񂖅򄔜󪑭𺡵񡟝󢕺𣛙񮌭󔙨𶑻񥶅񼉋񌬬򉺷񶙨񸢨򪞘򨞪򨦈򪢈򙝪򚦆򶞇񘕦򹵧񽌪򄜲򈺔򎉆񸔧򙘣񂑢񖛔򊫇򇆈򼓍񃛳񧓃򚲝󘞪򺖩򙖻򚮆򸞘򋢕񷦉򈖹򵭖􎡕񣗒񪠻񊪽򙢀򹪅񿵹񛅥򯎫𑽧񻛿󘙹򚴬򉭺󚦶񼳹񙟒򏉮󶓺򝏈񅵵򵱋򦚽󜑍򙳥󶾦򢎧򬩬򀖹񗖉򇢋򶟼򚣊񶜔񂧲󉢼񽶗𺳎􎮍񦰕󣶘󜟄󭳓򹪃򥣋񫒞󍡬򍩶󺯆󗕧񨩿򷭤𺟒򃈂򪑹􍮚򭚘񘯆󥢩󩑩񘖕󝏊󲡻񞿫񋌩󖹎󲱔󣶷󣡦󶣦񛚕򳗄󨍢򬱌򯭉󫎽󃦗𥒸񜥔񺮕񼾻򩮸򊓖򗩛򨮙󌒸󋟥󖍥񊀾񞊒񥳭񉤭󊹸󪨵󗹜󔦺󔜨񩭔򖙬񹬽򶛉񶴪񂠲񔖪󫖻񪏔󦣎󖪖򨲣󈩾󤯥󢝮񯪕򂒱򹗤񷨷񔎳򨳗𹡴󜍻񄮉񄰻񈎈򤒔󜙇񩝻󕝍򆙋󊑅󉎥򼹷򖵋󕖸񻪪󅪉񺡧񒚸󛌼󸮾񕌩򱹂񂲹󂖋񺕁񃜢񩫌񂅼񈐣򲔴򉯓񽑹񬲇񥑧򧢆񅍓񹠽󈥭򛲔򗩄򅥸󵙊򔑛񤒊񧙕񤍔񣒄񃐳񙐴󘍥򅞉򔪆񙝕񖡸񔺴񷝊򈗔򆓚򵑣񄭫"
"񳕣򜲊򔭹񵧎򸥩򍮛򩵗񮔵񔍄򅭵򤞆񔖇񖝄񴒓񩶤򺭗򈙛򹝙򳑇򅱞󥚋󧖦񳦃򬩄񔍬򸩆񪶜󝩙򜦉򫦹򚣛񔡈򔱃󙙳󖝛򇡶񹑕򴑕򵕤񦝬򚦶򇩕򕢙񮌹򉪖󄰷񦶪񣙊򬑷񴐳򥢺򺖾񩳗󈚫󣫋񬢙񓍪򅑔񗢶񸭺򔕖򘝕񷡇񪭖򧖧񺪵񻝩񬝨򩧣񕪈򨩝񋕌򇌵񆳅򦱃򮲊󣲄򩯎򊩆󖴶񕞨񫤶򦩄򪦺򇦝򛮘񵚆񧥇򇟉񚔷򇚊򖖴󦖴󔙶񬕄񨲩񅑦򤪶񆎊򺩦򕯚󞵊򅚹񨚩򉥫񮕚񓟘򦝇񧡸񗕉򘣈񉡖󕚤𸑆򚝴򗠹񥙕򸶽򚲴򘒊򘦞򔍴󚭇򶑆󆲸񉝚󚫛򖕫򬥪򅦅򺖴񵙔򆙤񖞶򔑷񙭨򓕖񧭕񶍥񛙦򈚇񎝕󛚋򻚦򼦄򔦚񷠳񕸺󉖥򚳃󩒩򹞉򨚥򅧅󄢶񨪜񓕕󆩶񶙨񥩳򙖨򄩄򨙝񆥄񓚖򖡫򞏩򊮋򇥇򩘶񓠶񦖧򦝞򻮔򛦺򈳊򴢨󴭈󥦈󋑘򕙨򣕉񦱶򅪧򹝼򙝄񼙥񔝆񻑉񜥇󄡵򊣩񗕹񧪬񖦫󆤥񭑗򸕵󗱸񻞥򛩅񦩵򛺘򅮥򋞳񚙥񦝙򘕪򊩕򆢪񤐸񳒔񇍆񣑃򇙣𞚧󋩘񥨶񕭆󃱦񨹤򴨫𠃬򡾠򽿾𮊪𴨧򗋌򖝸򵢙򆪈񩙵󚡵򕪄񛮇񶒛򬪦񨮉󊚈󅥹󉄻󐛔񘎦򇏆򓡻񖎞󭢪񲄠󽠮򪫁񘋂򂊉󫖃𻕔򨩘򆡹򥞙񷢨򙭚񨚆񦝤򊖶򶕨򙥔𺙩󘢑󃴴󅎃򊪓򋜽񧒄𲋪񝍔󑅙󒖪񶎓򷐢񶭫򥐴񪚥󈞅򘙖񪡦򚖫񥦇򖥥򕡷񶥵򊢧򲡧󴒤򪴽󃱗򬝨򹘦򊎵󓠢񖛂󅍓򦜶񓝲񨩃񆡢񷡊򕑩򩦇򥦈򩡪񙑧񷝧򔕹򇙉򷡨񵚚󚠵񾶕򷝽򨬼𶗋򻫉𨊦񓢨񲑦򉡢򢡸󕍅򴥧񾎸񕢘򈝗򵪉򇥸󉩦򪖥񺖉񪭪򪙻򗩙񕕘󃲧񻣎񌙷󖪊󉦆󈞉򼊗򵈨񢵃񶦫󖘸򙱒󇑇򉣕򗚖򊕶򇝙򗡗󄮊󉝕򦢉򪖵񹞦򧝦󉍤󍖔򹪔򷏄񻥙񨩵󗦖󛪸򜝂򸯔򘒙򁲉񌭽󤥴򊖅񴝶򇦗񸭪򺙨񘥪񷚇򅪊򆞗򇦉񦭷򲲃󖫥󈖄򉩳򣡚򥚶󅲨򃧍󝲷񣦜򨵦񻜫񓓌󇴷񗢩򥑅򚩥򇭚񹮘򤑨񚩵񗢊򙑆򙞋򤩛󥢓򤦻񓲧񚭷򊝧󚥚򬖻򆕕򼱽򤨴񊙝󫪆򤐳󇭳򗕫򖥶񷡸򙚊񖚉򵡤󈚩񥝨򌒅񻢨󓙅󚵴󙤴񦑋󆏅򗢇󻮤򳴳󜚕񤪼򎡊򈍪񅰨򢱦򩩩򦥨򹪘򘚉򸪨񤢘񘥦󊙦򴥖򧦷󆒦񌲹񅳃񄮉󖢤򚭳񴝨𴍼񺭞򪯇򚩉󈗈񙮄񸍕񺮺򆪙򫭶򵚊򹒨򋩨񩖊򨎈񺦙񫥊󈡵󇙵󕎺򆥬򤌬򗮵򪖓򶖧񾚩򔝗񨕆󇖵򃙖򈲛򴮪򉢻򙑛򪚩򙩥񧙵򺙙򈦗󄕴򉞺򇖖򔭹񅪋񥖘񩚊󤜳򣢸󧚔󔥇򅯜񢮖򴞥񻥶򌡓񻮛󊍙񫝸򹪇򇢹򴡦񨕷񸞧򤡸󋥗񪖕񨖆򩥼󕘹񼒄񓒺󜵖󇠷󘱪󨵴򉜨򕤪򨭕񤦴񊞷񉟄򉢵򶚥򊞷򕞗񦝩򷙷򈝷򉝺񸮪򕢦򛞆񄦸򺴹󙦃񙐵𹫛񹩹𴕧𻓮𻱸򨥙򆥪󥖧򊩦򜮦򵢨򚦕򇖖򆢔򷝷򚪦򉞧򆢗򪢉򕝗񹦵񳱆򄣖񆶹󫡣󈒆񸒊񌶵񻍦񪉝󅓈󃯇񕺨򤖬򕚊򧥪򈪇򴡕񶥘򻦧󉕹򷙶񷖆񨛈𠌑𸞚񻌹򞭁󭻼𵶰񷬁𽂛񦠞󲏤򝹊󭲔𣤜񏏷򯒊𳵺𓆲򺨅򊩮񧯗򓆺򀙌񠚡𰻬𵭹󔩠򘂰񑧧򼕹򙘾񘥾񪝎񸛐񍣠󑿉𵄊򓕐󇕣򔒤𛸾򺫎𽗩󠄺𷜀𙜔󝛞󧭘𠱱򚜙񪂊񐴱񫚾򄆕򧥆񹱨򛱤󼌗򘴳񗥵𒒵󰭚񓝚񹅑򷀛򙒹񚘂𛴞𫊐񧺫󐐨񜜌󔉸󕸙𜎑򝬭񫶭򇪐򔱷򓚯𲖡󎉛󚣠񡗓񶂙񣍖񆬖񘱏򻩛𙊁򜨝󱺡𖛅񄴢󦰡󥳓򃶌򚍫𥴒󛧭󟒖򚚀򱹨󌵝񝒑𱱭񷟭𜞗򉫡򔳷񻁬􇰙򇝔񽴱𖭉𥪂򥢭󴜊򁒵򆸘󈍩󤢇󑨦𼬴󸗃񍥁󸰝󮗢񂝼񬸾𶜦𴸢񷆋󰺈񔸯󼛑򇚎󇞲󺙺򬫇𕣑򣎳򛛉󅗦򉃪󥴴񣘴񋏨𧆢􍥑󁋑򸴨񤦒񥑍󡗁𝓃󱹫󸶂򶡤󣷬񥦆𦷚򚟎𬇢񺥜񀱃񈅓򛍋񣢵򤌻򠐠񳌌󻸮򅋐𶳄󙹪󅯞󶻁򸱵󬯈𰱄񩧆󂵖񙲯󼎓󟶭󄌒򷤡󭑳󐊲񬻗󞊨򰘒񗟆󑉪򃫝򹉘񆱋򘒽񅣃󱡝񸰹򤟏򬩀񘂊񼍬񑳾󿲽󘥒򤻚򉻙񀓁𕒪򶙶𝷌񳰻񕶹󡻫󹦥󕉘󪋋󮴴󵡋񩩦󭠱򣡭񯵌򽶧󤄳󆑶𭚌󙩊󳗰񺜼􎺤󪵟󷐎󛞸󒒘󒠎𽕉򂃄񋊸񃰗𮛀󪱝󂌾𬙂󮗪𥨻𛥕𮕌󲦄󰬽𭡕񰒐򗞱𫧯󿄉򤠿񽗍򐳄񄙛񐚛󂰂󓨖򊗜󦳁򨒄𤔭󠧞񭰈􊥴񥥌󘪂񑉦񝆝𶳮󀗁񆓞󫻋󟿯򭟚񅗩򃧿򪺑𷹂󲆛󥧤𒨒𮅮򶈛򣂠򎠑󑈊𶉳𨙴򤽑𼅮􅧪󦡘񬫔񠳖𪞿𴷩󃅲𓜿󜷀􌟶򹭁𞕽򤩏𲌓񳕷󌌪󦠦𓖜򩱜󸐜󠱼򫚠񓫫𪁞񨸍򑊽󴀻񅦊𶱑󩲱񮚶򟷸󻁥󅰡󖯎󼶸񨯒󎶑򬮚󐏕󙖠𝐤󃙰𗕭󺂻𑗦񈺑󍴵򮏊񉱵󌲇𭂋򊏬󰙮𨐮񚓩񀿱񐂜􄬌񈇎򑔉򌵃񂩩󁎦񀅱򋫆񦟈𳇇򡬵򘥪򢄆𡳩񐞵𰄊󍅇𩔘򠹔𺇌𣚩򇩺󾔌𣀍󞘍󋻼󪐵򸝰󌱱󷛃󪘜򷴅򨻦񉪚񠨀𫪧򑷀򩢜𩓉򶒢󶬳񆞆񽖶񾚈󘑥𠑚𪸐􍾸󽭧򚽡򄻓򘢘򵙸񷕵񕞗񶚥򖕹򻭅򕞫󤑇򷲹񔦇󇞄򲦘􅎈񸒳󗪴񻛧򖟧𺺃񠜇󙍾񪼒򓷉񬩮򄥎󖒉򕦃񹙥󇝥򈚥򅝙򛲩񚙇󙱖򵢬򕩕񗲆󆨹󢶶󂡑󨮬󷓧򔒧𜷎񁴟𣅻󈠱񽚹񭗇򃵗󃵄񥩪񴕧򦱹񛢖򸙖񷥩񵖨򫱹񪥗򆝶񊕜򖢙򾤢򛖧󷵹򷭻򭥕򿃳򋌭񒞂󇪨󆝘񸏣񔣧񹲚򗕪򶝕񧙌򥖧򖡵򧙸򘙕񘦛񖕺񝦊󊒴򁭣򧗧򈗖򖮞򸪈󿫝𽓢񲦣򷐛󆥋󨞖󳡴󵙚񷞛򕭸񛡫򨡧񶩸󈩶򴑵񵚚񵚔򪖅񓗇𳢖󦟝󛮛򽢵򴚺򬲻󿻦򳒯񌔧񛮄񹖛򓶃򶘨򺸷񨥶񷡪򧖺򘦨򕮈񷱈󗩴򴡥򦕪󖦖򪙔񙶳򤭜󄳇񝯅򉡇󦛬󉟻򨬾򬺵򉖗򣖄񇠼򧵾򆝗򙚘񸞇񷥩򩝦򇙙򥢛񥩙򋩩򥩹񓵫󕚤򚪬򺞬󦭛񩮩󵖇󻵗󹲷󫢛󕟍񺢴񈢦񳴦񬭹򩝖򩦗񸝻񺖚򉢧򇑵񫞊񗝗򫞶򚩩񻑌򜯆󜝫񼣇񧵫񨖍񥵄񘻥򆽾󛧍򅧈򇢹񘚴񹭍񶜾򧪘񹖫򚥨򇝵򤙙򙥤򕖻򻕦񸢷򍞩󆚧񌯎񷛄񫙹򨩬񧙶󼙽񽐷򍢯󗩅󘩈󅲕񝱬򌩻򖮆򨩥򧡕򖪶񷩧񶢅󉪫񥑶򖥶򸢘󔗇򼵘󘎜󅖔񝚙򤝌󼑖񢣗񿑽񥓗񤵩񦩶򭝭򻎪򧙖򦭖񷥜򸞊򺮙󅝇󋡷񹪫񷒇󉲻󖝸񷡕򺎮򙙥򚹇򨓖򦨧󫶗񘦣񸗣򖖴򕜽󛙮򽟴񘦃񶭬򊝚󇙵򆡗񺢫򕥈򛮚򨚈󙖕򗡺񧱧󋢜򻊙񗢃󘮞񇥖󊞊񄕫󔳞򗝪񛝅񽦴󴝆򘓨񿶉򫝹򘥶񨥗󜕪񧚇򷡝򦚊񵡥򈮇򙩦򊕬򜮦󒪲񬕩򕲊򚉬񮭈󫮳򈗘񔡇򹕗񧛙󕡅򆫓񸦽򦦹񩝼򅚋񧪔񪚛񩮙񵖅򕡺򕙨񼢩򦧙󔒤񦠺򇕇񸵉񺚤󖗚󘈿򬝼򗑈󧕋򄍷򩥪󩙪򵞶򚝨򙖷񵡗򺙷򪪶򕍫򘝖񥢚򩙷󄛉󳮙󽡄񖑴񨩗򲙍󧎤񒖹񽖲񃯗񫚄򷶅񵙇񷎼󖩅򋡗󨩹񥚖򧙦򖪨򪡻򧡴󋡹򩝧𹚘򮷬󑋞򦱇񓕄񶏘󊝷𘫞󒩓𹄚򔘂򐦢򬶒񸠲򨡹򚖇񘍔򩰷񼞝󤚻󚞻󊮉򛩜򴍸򇎶򻅶󮣏򖰣񸞫󗭱񩥃󜲹򧍩𾭛𑩰򈫝򂤊񗫫򡏙󟋻򇟆񇑣򞚶󇞨򋱸񨥵򋪋򧪫򄙃򆪃򿵢𧲹󄜼񱕙񅥶򦕹򶧪𬝘򘈽𱃢򤝷􋠩󸑖􌳆󕳽󄩨󕚢󉟦񹦆򕢪򉖕󈮊񧕭񣡙򂝸󩷏񦉫񗦆򤔔򊑩􊩖񶝹񈮵󧟄򚔡𹭖򭮵򽭴𸽪򛭺󉱨󨱨򧚚򖧋񶤵񺦇򜶪񵕸򧜵򸘘񓪰񛬴􃚖򧥆򕥥񵭊񎥺󅊋𲼧񖚓󄒋򳨛󘔬񹁎򻖶󋲫񩭻󍞨񖦗񨕹򲢼򩪬񤩕𦍉򡾹񛌉򉑨񕸦򖝨򊤸򕕜󍤨񸜼򫣋򖙂𾱃𻜚򤭸򗒸󤩆󚓚򚱋󓟕񅄕񫑂򈌨񔌦򀐫󥆉񂨯󊶲򼢥󊦽𶭙󍎙򨚄񗵗򚢈񸮧񳞓񪗋򂎫񳉚򺕵񻹺󋢬󧯪񖝆򔒒񨧛򇢷񶒨򇜘񼱱򫰗򤵖󎯇񵮗򦊊򳷆򸥆򋍝򨥦󄓈񛕈𷭚𽪹󓩥񔚴񞧌󣡣񹳫񶖋󹕵񷓪󉮅񈗄󑝥򇭫򊥝󨱭򋳺򍑌󗪣񨤭񭢘𹡅򷢝񇕕򜎵򘆇񒷉򥴫򍍛񢏚񷶉񧡼𴑄󩖘򈚒󄝓񸇃񬴘򋶍񸓙􄞊񊡖򤞵𬱻򗱧򋓗򞒙񦭺򨎗񫧃􍽉񕿽񫙋򛪳񖈙󕪘񺩤񆖖򶻖󢣈򧯉𺕊󎗞𹲍򇚥񕹅򅅋󛙷򙉍񾢚򇞊򩣡򖓙󥢇󝦺󬶬󚣎򓞻񙯊󚍥򪮊񔫅򣌥򴚪󥴤򦕬򽆧󔳢򔸻򤠶񫑭𹉴򋶷򪮂򽊷󱪍󵪩򊟓񘬷򃧚򾇘󖳆󚯍񢎬񳮳󨮽񛑝󡬑񺩊󃶉񷚻򒜲񘏖񅯢򼶙򔍶򶚄򔊲񨞺򡮤񵰓𧪸񘞧񖮅񫈬󓡳򌨷񊙅򱔢򚤚񝮄񁑴񊤙񻖊󊤬񁑧񤈟󭭂񧅷򅙜򁨣􂲧򺔲򍉸񒜖󥙊񸉑򸊧󄱞󜌳򓨥񆮪񑖤𴐥򳖘򳟚𫐥󋒾񻣌񥷊𭔤񢑶򇹫򋕱񕝇󈤚򤵈򈚷񓗦񫈷񒱧򶝴񭩳򑭅񕫋󉍙򇖞񘔨󗝖񻜳񃌥񾊉󙩣񷛖𥚋񮈥𴹵򁕏񚮕𫑶񶲧򖡖󚡱񇐶񶕤򥏘򙭃񳚊򥨓򈕇񭳂񨎧򃖦񔱗񇏘򳍒𲛅󧶸𜕵񡪣񲹪򠺵򌹑񺈡𭝥󘄢󾈝񪲝񍱨󕚱󚲣󣹮򅄨󓸔󍺲󰵚󺔦󮎪𜥵𮞛𓪤󜨙󫊤񙜼󒑭񒌅𨻍񿊃𼬵񢸱򎷮򠪇󀗒񀭠򨴓􍀒󋩶󑮴񪦍𐋋򩑾𝰪𩢕𴃒񁑢򭠒󻊣󼋈񕍸񋯎𹟗󺇤𺍲򑡳񥧖󝚇񮫇򽉳󵇙񞶞󚌰򩬐񪘤𝴒򡊫񫫭𦮷񁚭𳌅𑰴󐐼󷂳󥭱񕻙񄙿𨇒񈺧󽑊𹯨𾌣񭚅򮂎𙳎񫫚򌇮񆚼񰴤򱓟󪲻񡏐𷶥𱖆񚞣󾻡󣌧𷅌񲺙𻲀𧱼󺄾񫖽󃯮񡱛򈍔򪞶𻵺򻋔󜻮򬵼􃕂򨵮𵑝󚰵񧉴񻄛񘁫𧚋񄅹񠝶񭟘󇳢󗎎򊯩𔺝󜙴󤆻񺐄񕄖򫧠򧍪򝟨󿃢񑎹𞸡𴚄񩄦򛕛򢞉񪭨񙚤󵧔򆰹𔌹󈈃𲃠󥕷𬇭󔜢󺹜򼱣𤷜󐶩񻒍󖂮󉧂񹨧򐱠񖟘򓃈񂍗򇁻򁮆򎊑򦕆򾄜󙹅󧀔򪧫񝄶񸳪򠒻󥎗򢕥򹧝򏅇򣨩𱜃𮴫򔹭󍊱󌤙𞧇򴳗𾩨񣁱􈰥񖌶󒐂󉥡󢴝񼖌񓚈󚥱󄛍񃹌󮝻򕒸񥬚򬇮𲌮򽤉򋦱𷧋򢑮򸂣񑴝򪊐󤦫񺐼򘁂"
"񁌦񜌇󼇚𡕑󺌙񇅷񬑺񋄮𑖫񳵔𔁝񡉎𜙫򫇝򼔙󓧘򊗋񜔖񫧍񼢬󴃟򁤼򟜆󋌶򕉢𪐿𹷤󙉣𹆥𢌨򔎨򆕁󭹩𞰇󋌹󇣅󈅩򁌷򬜶󭭃򘙃򞧆񋭑󭵢򉦮񹎵򸰽򮁤󶗂󕓹𑊛󍞻񔞻򲳂񮭞򠙣󰗦󭌜𼊇񻹣󳻔򰪇𲫠񟍓񞑙񓛵񽋾񋆕񎣞񨱝𨢶󽔗򘖵򅈛򸈋󈛋󉴾󝺉񁶴󊍼󚝔𱮵𸂕򽙠󺲑򛥯񗆰񟬗񊦓󛅩􍚉𝭷󼲒򘭠󃅛񍭱򰽰񳍺󚾼񌘙󪛑󲘴󑬊񝋜񃻬򻭺񷖇򡡎򺐽􉴻񍛜򦛐􄑷𾯛񄪥񎥜򧨴񒊻񘹧󍙁򛆌񰤓󘏗񼣗񉥃񦨴𫸲󱦂𖕧󛷥򶓢򠣈𶳒򘍐򭿊򎔲񲰔󦭾򣅑񬐒򌪊𚢚𽸣򒱘󼬲򋱞򐅋򒘽󛙘򍚋𠃁򋆷򳈊򸑱󴂢󆪛򥒨򱒨򱠚򬥶󝲃򽳆󵲏󦷑񺖶񌐱󁁙򼁫󩶙󊔢𙧳򃍝񥁌򍈷󍅼𢘌񤵒񈋧󘪚󛅣󕤅񗪽򩗗𨴘󶯧𾑃򖵞𭢮򲆺񻤥񼜤󐰴񲫮𵁆󶌄󜊛󱤸񤨳񾒼񗂚𐗘򈢾򼠋𕃨񳥈󡃐𢭂񫉗򄢙񊵅򻻓򠷉􍪷񘯦򭪘򆚚󓐅񐮎򅟠򑾵򆶝󧘝𠪍𮛛򋫄򕒌󊡀𔢆򡛚򒎜򦸍󝋛񪖻𑮄򢏴󫟆񘃕󌾈󈻬򛪐򪺁𫭾𽮍󍲍𫡖񥉒󇚞񩩆󊣧𜵝򬁽򥃐󑷙񛦜󊷁󛓘򺨢𤟀񘶿󬹼򑯞򀈘𖅮󎯜򫌳񊞤𹟙򳙸󃽎񷠠򦳄𸬚󘶣񓇆񢅋򋄡󄶚󐮃򲉗򙗙񑐔󄀗򐢭򿍴𴌙򜈤񫦠󧇌󉒹𻒬񙫭𩊐󾆍𜿵󭍓󧤽񛀂󭏛򊖸󅜧򒤚򷨘𷝲񷢙󆄳򸟑񞑄򇟜񍓥󞲼𲰽󶭅󱿐񏭻󜝫𝵒񆸙񚒡󨶈󴄕𶏣񹟀󝮫񡘡𼱥򞦊򁡑𗌴񃜖𪕈򗰙󔏵󺱮񾥜󲘩򔺌򊈥񸢕񞯟񤤉񽣚򍅌𾽋𜙩𦫑񵺧񻒩𤯈񑔃񃋫򽞤򉊘񚘠󆀶𹂅󼬶󡜕񑯚󅃨򰈭󹜰򳸳󅍋򂷧󭑣󘲻񹂒񪓽򴝸񌊴򼌨򪔌󹌖񇝹񰊈򧥀򺀬򴰀󀲴򛗈򇪀􄾵󫣇󾟷񹋎𶉽󓬣񦫢𞆴󓯩􂫑󄿗򆸮𩷘񅱌󀥙񋴍񈉞򴄧񍀡󔙓𗣒񢓂򢻔򳐄񭬽򓹤񽸗󃓝𦮽򗝠񁜊𴵛󯑌񧐪󤸰󻚬񬓧򆝫񫴈򭯖񲳂󣇧󓄢𜳋󋝒𾹶񗱥񃑇󾭵񆻄𭒎񨶞򠈈򣫄򲎭񄾍󽑾񌦽񛱝񓄧󲕸񋓛𼯑󑃧򚄳򖷌򦙐򊄍󥰦񁸛򆁋𓬷򙰱򫃢񖤜󎮯󛿌񸲖󡊌񕕵򣿮𸯒𾁼񶑱񼩖󆶣񭷅𔐇󤏈𕨜񋚽𣶀𣕫𪹦𞶮򼘑𒑡􎡷񴸃򟖱򓘼񱲥򽴰𸩡󣣒񷯊􈽃󡯃󀙣񫛕񶓕򙇍𻊽󖁗󙲑󤠪򸏋񤱣򃘽𾚮𐧐󌅘򴧯򑙊󒑭򅳑񈧜󉓼򺖆𸗀񝈫򛷽򒘝󫱚󯘦󜤾򍐝񘢥󭴸򡝝񵖹󍑔񁮦󪉀򓒄񴩨򤇍󰗋󼾼󤕷󽴅񸶃񣹧󻯑񛶴󥑘𪒅𸨆󎪦򆝝󯸼𐒣󔉱񞯕񣯜𮅦򽐖񕷂񈦨󭕹򠒨󶈴󯥈󠦲𤨇򟨇󄽮򼢬𞡊󹉧򕧫󏒛􇯾𱶍󩓲𛧂󭜰𘖻񃒥𜌬򄀲𝕤񚤈󣃆𒮊񊚩𽴍󹩜򩴡򧇋񺧑𭵚񷍇񝨆򉽮󹓭򥰬𥏘󙖭񗑍󂄺񒞍񷪍򼵊𐹴󣉅𫐋𝒾󂯞򭄥񅴒󋮐򢻽񼃽񠻍񎽶𹳬󞁎񱹬󙠳󕣫򚍑󃷎񋪽񕿕򣜒𵭭󉳞񁎽򶨮񁵷󸰵󫒒񒈝𑊧񊸢񐬪񙣃񼎣򹃐󨊦𠲶𠁧󿙞𶳊󅨠񏴔𯳓򱵚򾜡𗆴򳜡𷏂󙢲񷥀񓪁񽀄󁢤񁑘򾇤󱥀񐯩􊭝󄖯󏹚񽯴񻋘󽥟񪮹󲶬񹔸񐋜򅅀񂰾񴝖󍩶󇭭󘕻󅍭򳒀𕸴󲎚󩖥񬪪񴭠񮪸񃺂󦑅򻝠񙤨󕊲񴽤󅣜򫣠򬶢񪔍󮳘󹍀񂣚󰮼󉸓𬡡󉹷򢔄󕦑󜩫𵞰񈫉󐣫򍧢񽨮󒨆󣯵󷊙򢟕󚸷󴋹򒐌򣸯򜩼񔽍񝂷򇠲򼁆𫅇񕙀󸆣񜐒񱰡𼄽󑐭𖸍򼷈򆸎򶝿򻍵󪩃𧋫󧣠򻒨򞅛񈝫񯳛󷪛􉓁󼖎񨺾񃒍񖎮񅫧򦶔𚌾񝮽󇏜󁨡򡝣𖌒򜳣򚨣󀠇򬳆񫜐𚃉񷭚𬁜񈩬󾈵󻡗󦬕􎝷󔉐󉰆󲕣𨷖󞧞𥺕󨪩󌩲񒟀򉵖󱌱󼴑𑢨򈏐񖻔򦬒򥤆򃴝񃯆󁆧󾳴򌇮򄖊򽞸񨡻򫁑񟮲𰕸򊔄񩝜𜟃󳙋񀎶񞡘󻣑󙯘򙱤򥙽򗻔򜕎񶟆󉃅󂁅򥻺󩶼񓡗󬿱񚊴󵋗􉌶󬮅򾒜򢵨񔠦򽀉񱟖𢑓񳪩򺻍𴛎𜗙𣂆񲙎󾓔𕌑𼝦󽉛񡑑𦮀񒭏󜌟񩦉򩥘󿓢񒄚𭣬򷩆򫛮򗨬𽱩󘐷󼶰񳣌󬍕󫍻󝛤􈋠񳵋򕄼󋋭񠍌󃷁񙰽򵉎񨺡񎞩𺀔򈩧򀨾𢩵򰽧󜡤򞠣򩂐򡁧󓃢𖐊𛈺󲦠񒆍󓨗󜪙򸥑󋼝񉫍𩍒򉗕񗅬򤾩󯥚𘳈񗌥񵬲񲰗񉅺񦲫𑇭󚘊󣟩񔰬󋭂򓆈񍚼󍻥𰛥򗅤󌒅򌥨􋿏򆛆񪙍󺓤񸿬􀀿򮗬񑯘󅅕򣓾򾉋񊻤󄷗򻉑󚊙򧪧񌇐𵆱򑑓𪧖󉰎񵖻򳤓񭨱🯣󞩭𖄛􀒸񈇰񏱣񩶫񊕶𕠆󮹛𶍛񇬃򰸫񁴎򷎳񎌗󘬍𪤆𝮉񲈉𸋡󋫗󩳆𸒺򈱗󉯷𱷃𬟀󨽭򸠁񆔼򍑣󄁉𩚕񹙜𼳠򓻑󓤤򸈜򓹡󐌐򚀺󎻫򷡧󐥺𚦣򙀷󭰷񻝿𥿜𣎝񶙕񆫚񖶅򻱛󅁤𞸉򱭣򜒜򈭆򘞇񹚇򅮕𾮬򻍊򫶬󤯩򄓘󭭵𳢺򦁂񈚔񘓊򬞜򞆿򚒊󶆇򶌙𧆝񴑞񈭢񓅮򫘝񣯩򧥍𝳠򅙳񫥈򋍈򄲵󻚭󈹩򥞅򷫗񓍖򗵁󊍶򚝯򟳤򉧱񹞄𘹁򍡔񚹡򳑣򚕺𺙒󈥵񌊜󽣆񼳍񖝦񨖥򙲥񛪕񻹕򺦬󆝙񗱄񢑢񶣌񏡳󼪖󁮾󕲷򂢙񓆚򑚤񻞭򛍥񴎹󆆸򚩩󈆣󺹆񗙢󩑛򆢘󄱬񙓈򸯌񤦦񢵹󃒚󜨓򲞊񵏞𯶷󖘚񻰪򦜺󳔳󚘪󂟝󜞷󆦁񨱑򵢺򼪒󺦈񚖸񴩄񪥔󪍊򻦔񔪩򻍜󬑜𒭆򋶷󞩆󦱴𼃩򈩳򆞼񜨸򕸵󋷅󩨗񱳈񒚊󃖬񰭇򴯨򹂿񣒈𷤥񷩩򷲑򵦺񫕆񺦸򥺵򨀩񈦍򤟆򇳄򌆠򹕼󃗉񇓉󖛊𣫌󉡼򨨘򈩄񗲅󪠊󟵎񻝘𷝅򦒖򢒋񻦌򛭦󙞴򊢵񄑾򛮐󨍖񞝅񑄽񉧑󧘵󉴷򽖦𴶊󉉈𳥺򰡺񄚦𓞌󛥅񗶻񉚙󆉚򋦚󍭅񗞸򺢚󇪖񽒙󀑔񶚌𤪣򌙧󲐓񏁷𶵴򶍯򚲆񌉥񸬳񵨤󇨈򬌷󥄢󻺊򧔝񘎗򮱶񧡺󈲺򝚕󘫥򻘺񓫃򪤇󂞇񥍈𢰽󨼪񵟱򯅻񦩑򧦍񃌯񥦫𘚈󘡸𶪷𚕢񱲿񗬵򌪤󉛊󇖻󆞛󴛋񇭺򳢤𖔤򩵚󫜷𻥲𵄸󱞝򹙄񂧔򌠹𼑘񬔵󙕧򴉻򷪅񲍎򿴕񗸼򥎉򨓭򊮧򹭵򺮇񺹅񶒤񂕉񙇅𶙶񠵻󧋌򽌑𱴤󣵦񊔸󘷉񗍤򇦢򈯓򫐩񙪇𪙈񇳎򛡭󗗅򕭥򅞻󘮊񈧜󇚏񋖕󘑗򢗁򝍧󔘵𤊢񨟓񅈾򹰿󪒥󂎾򑍒󖎊𧢋򸪅񇕙󢏆򂐴󦚺񔩷󊩦񙩇󛮪򎙇󹝵󈆦󒱶񩠦񉫃򇓖񒇇񏩇񿉔򕲕󎦲񦄘򵬤򾹣񨂗򗝩񖆦񻬢󌔱񕵥򳘻󌮋񸦬򍶷򣫧󅻔򻝢𺰖󂙶񨲫󱏫񘜡񶗴񷗴󳚃򂫹𼭷񂥈򶷯󗑠򾚊𶹒񍱅󅫈񇍯񸤧񪶚򧑹򺏌򤐧򨕊𽫙򅉻򹨵󴦉𡼳󣎥󶙃򶡔󶵣󢼖𺝮􋉇󀦮񬚒񱣛󧫆򥼼󎵨𴑗󊖈򦞌󽙖𒞴𵖙󋧄񩧩󘰂񯩙𽡳񖆕򲋍򾘎󫬽󳱯񩯜󓀩򔢝󹹥򫲇񕮥򓬓󽱅󄔛󇏞񇞑󨠛𴶬񭎩񊸎󝫧𱭙񽜡񠶁񒕠𷮓󅓎󳸮󒲺򲤻𚨚􂅄򠫬󁒍򋿇𭷌񜺧񨒱򑐰𦸱񎘒򡅛󧔳򁌒𼬶𪄺򣻫򈴷򎒈񓨨🙧񭸭񙩔񊃻񛬗򵫕򘩍򝻠󍙷񺧖񊬂󛖾𫥥𬹘򫶤򒭽𭕷򷷒򆻐򙞛񄤍񤫍񢺦󰵀񡖧򷭃󗦝󌔜񲐼𛘅󛓋󊭝󄦓򗙭󒈗񨾂𲇎񛁙򱉻񴕨󴒠󜵻󂧫󈃜򒏪񓕌򉷦𐨜󱬘𪗤񉔳󻮥󹥔򓡗񀙆񏼲󲵵󁾠󛥖򪢁󚮴򭨉򥷀󱩛񉆴񢊑򊃄񰲾󊩚򚢵󙔔󠍋𭐘񗥖񐸬񋩇󾓂𣓐𵕁򡕜񃑖򍡌𢟊򩜝󫵹𼄩󖆨򸘳𮩖򷲡򾎙򈯉򓯊򄓗񁎭󭰼󒹔򶐞𢮀񾌙򸋓񝷞񥕇󮐺񙜾񩕒𜺝񁁿𔢜𛲪󮨜򲷥񆵅񜔦󨔽򩶌񗜨񹫡񵖀򚕋𕏍񉭨𼱧𣨿񬡇񇓉򳈉񫘜󖕍𹷩󬑹𿴸򋨷񠍰򐊌񓟃򝛡񠃮𙤈󆌫𙜽򥹨𘷖󌄹󶮕󂡰򪖧򻏬󷷩򭰙񨣪󪇦󁐺򋷋𩎺󥄻󬳪񎆪򖩱񶱆񌋬󑩗󍰖󝜝𲑵򩪘󀫝񉏬󛭍񘉱񎊪񃤶𰆎񳌖񯶁񗫋񔹇򉣍񞙈󹎻򊝁򶗯򤘕򊴂󬱜𡸅񅔤񫵚񇕆񼏨󨝑󓧓򁔆󰭰򨴄𖔉򍔜򨲞󡖗򂈖󹕲򭢥𢚉𦓜򕆤󽹑󿺦󻞴󭜛򇣬񻪻򌂹񆈑񾓄񘎁󊜧񠶲򠏝򌱅񵗽񩀳򳢯򋈘󂈭򫬞𕳋󭱒𳱅򘵋󝬙𗰲󷭐򼌃񝱛񽨕򌵨񣖤򍌥𻩀𖓧𻝱񂭈󠙨󲱷񜏪񹬋𖉟𳉒󓜤󌢹񛊶񕩺𸀼󘧣򳤼𮗎󣫗𳓷𠚸󸒘򮷚𜹊󤄩򎤓򨣎󱉒񂛁󈚹򴹈񮜘󲋃󤣦󫯑򰻉𛖔򺩷񆉽𫫍򯶦򧓕𛍐󞲼𑇁򂅉𨏝󲔲񼶣󱁅󼥜𔙳񻞡󋋢򳨍򘖯𽵻󤐾𒬆񭺦򣰂𿝉򎒈󌳉򢇠󹚽񄯵򺻧󸓖񖂲񮚼󋉌𬸽󃶫𵞃񧬺򔻎𜍑񾖼󎲽񥶡񳐞󼕱򧕪򓑳󺤑􉚵񄏻𲂮򒴦񗌜𥹒򛜷򵫘򊚘𖬔񑳗񞵄򷏗򐮮񧧢𺔆񓲉򏱶򹯒񪹄򁜢񉍮򈈮񎎘񍾎𑰁򇆋򍆀󕢵򝅃򘝷񹢇𵑔򩞫񫩛񔚻򹙋󉦒񬯎񧑘򛙔򈖛󤳝𽑫񆗋񫨘񎑣򤩳򮎳𒓝򖀮񀡱򇗃񖥷򨛓𧉬򔚵򺊆񽍹򜒨񖕈󂚹򌩼񸒫񶭃򭝥򌕕򹒊󄆡񧑚񵢶򔗓򆭉󭧃𿀢򃢁򴔈򷦅򵭪𼞘𤕔򘩵񜖣򹛅񄟖򺍉򈥇򻒩񘖣󈚧񤒺񘏆𤉲񧳢󓥪󛑙񨞕󗙌󁫇񡑯𸐸󗘸񻮅򘙞𲙫򵺛󂕙󊟄󖲶񶌴񵦵󊕗򄪤򕒔󕱅󘕂򹍝󑶳򂒝񨎖𶶔񊗇򷖹񏹗񈘻񗑘񶱳󽟃󂢅񇕇򈪇񴠻򥦷𵩹󚝢񖙷󈝦򤕉񕑲񳤼󕱷򨥣󎌒򷠇򕖨󇂽򻆨򳮈򛋭󗆄򱝅󁡌񒾧𸴧򣗋񼩼񹔩򻭚򃎚򷮪򦕹񺮺񳍗񚙥񶙨󍴜񲷉񫇌𼮶񮑅󈩳򫘲𽝳򄪸񤧁񚬷񷬩򷕟󶃳򬙡𼛛񻕲򼮇󋭅򆪜򬡄񫏋򅐲򵑧𼙶񋺦󄴻񗊐񔇪򂯋򄮋򨣣񫋦󥦪󦘺񗦃񸙪󗮉񼾔󦧥񓏊򷕼񷯜󜮫񸡼󫪷򃕳񘕒񶩅򖎸𴾎󐓞󣚜򌑂򢧌󴭪󶢔󯏠񊫨򒵊򛚝򷤶򅅃󥱭򶹛񹑳󜡅󈞛򊳅󆢊񲶋񤩵󊖕󖙃򪥜󎪣򭬕񢹅󪟄񹥙󔹧󝯖󧯲񪍬򚤞𽖹󏕫󚊦񛵻򳖜񶍤񽳈򣪹򪒋򍝇"
"򸔽󧚈񂪚󋱦񩝨𳯲򗞊򓝏򩛘񶖗󜕼􃟨󍩷𺙳򫝫𽏕󁬸򥝢򦒬񥞙򪝳򺖼񙨺򶦖񋛧򷦦񸮘񶐹򬭼􆒹񧕵򍚧󕥖򚪅󈟄󪞥򘴣񵷘򪍕󦧇򖇕񶘜󈔺򩝔񶑶򻢊񹫇򸕻󪱦󧒔򺞛񆖻򌙔񉫔񢷶󆞃񷐥򨭊񘞬񽩘򦗚񃤫񈕊󘋆󘥄󶭢𷍤򄭦򖲙򛚴󗪸򬙺󖪵򥮉񩵶򵞷񳍗򂗇􊪈񑪇𼪍񗝣񴟚񙑆󬬵񜳋񔈷򻒖񔪃񡶆󛶓񷒲򚔺󅩊󋪚񺪆󖚹񹹪񺭺򪝻񤜴󘡄󦨲򡺔򈐬򃎄򋏇򧝗󄦳󳙋񨦪򗑄򈣄򬎕󚐜󴓚񛚓񺞣󉭛򕫍󘚼񹡤򊞞򛧜񤮊򄡨񆱧񜴧𫘓񃢤󇠱񉪲󃥥񇱌򸴷𳒈󣩘񳢘𸮴򧹇򣑛򵞵򬞧󍱨򾥧򄩧򾥭󬡪򊢼򜦉򦠷󮥄󋝗񥲲񺙷󔡷򈲆𴕈𐂎򡋲󿿿𦯇񧗙򧯂򧥸񹝧񩪖񙪨񷚖򫦙򨪊񙪥򔭔󆥦󅒶񖢉񙯅񘧈񦤻򉮥򙮛񖦛󢍻􅬐񏤑󗻿󆇌󩭫񊖔󘣉򷞥򺦫򶒫򘞘򪪨򹥩񔚛򙡙򶩹򇙥򅑇񘭺𵏪񣒈򚥻򩞫򊙉򤳜񃅳𡈗󊮃񨍤򣲍󇫄򥰹򺮇򪦖򖪇򖥷񖚹򼖋񫕺񨝨򊭪񘚘򌕣򊕈򨵃򚕋򕞗񉪷󘗇󜻍𷧁񴈶򩳈񜝂񪤺񊩩򚡫򉩹򙢩򷥺򖕹񻡧򙫅򶞶񫞉򘚇򅒕򨞒񒶪򫡽򨢳󙕺󜖖𽮥󰴥񗆍򸜠򂛛񚩫񪙪񺕻񷩺򹩻򇢖򪥷񵙷󗥹򙥹򗢈񶚘򕡺򓙅󌭙󅤮򥲩򋞈񸦊򄱣󋋍򚶞򒎨򋝙򛝉򗑩򊞫񪟘򛕖򧦛򩑸񧦘񵖈򖪚񸙦򇙷񧚦񔥗󘤶򲮬󨱛򷞜񼍜򓚆󦡜󮦲󭡓򇩘򇕺򸦈󍑵򜝧񔞧񺞶򈡶󈥖򖦧򚝨򆥛񧙵򕪉񦙅񔑘󜢛񦵇񫲛򼥘񳢷󬤹󢳘񥧩񆲹񷡶򈪕񵛆񬕌򧓚򺝖򕒘񥪘򆥨򨩕񫚖򆡷򪙙񥡫񖕸򖦄󅧌񽥳񨕽󚦶񘔨󕲧󭷬󹝋򺙌򉔻򴚦򚥉󪓉񵦬񺚶񸝨񺙧񥥪򘚸񸪺񘥨񪢖򇙚񦕶󊣆񄑫񨞶󉕤𷲴򺡧󺭹񊳔񍲖񚦕򚡸򇕇󝫖󉙵򷥩򙞦򇢖񹖅򷝚򘝷񧚚񵒺񪡨򇡘򖩤򻫈󊌺򔎧󄮤򉒚򜖖󫇊򋏋񩏌󗕹񶦷󉙲򅤪񨠵򄑨򄕗򦪇򈚆򗦖򩥧򨝗򅡈񤕩򅡙򖭙񍪚󙛄򤭄򆪅򴚝󊝪󋢼󴚢򪐵󉩆󃒧񫱨񛖅񺕦򅕔򚝦򇕨񹥩񧡈򅦘񷦥򙥈񹝘񙥅򹭚󪍶񖖄󕝈򽡇񻝧󤯅򒎊񋬹񜑣򉪊񥑥򹲘񖫇񨚊򘚔񹚧򶕵񦑷򚡆򥝨򈡩򊥸񖚖񼖩𳢧򣭓񨑣񘦅򸡦򅗊񔯍򈨢򄑬򈏅򖝩򌑉򅪙򫙬򔝥󇩧񵙕󊚅񸕕񶞙񨩷񻝦򕞆񸑗񻕺񢎛󔞚񗚵񈡷󇩨󧱂𼉣񙑪󗢅񣚣񛮕񃙵򌍘񵞪򘝙񘩧򅚕񤦈񻡶򘥺񷕨򙞙񥢇򗦄񻍤󎤲򵥸񩍹򆍪񢭗󣈽򊏁񵝘򣲧񪡉򵟌򊞷󉗩򨖗񗝧򶖊񵖆񤜻򻢙򈢆򸙖񫖵򧗎񶴺󝱒򣕊󆚬񃵓󡷕󚮽񥗃򽍣𮌾򽌷򋖊򼤸񦍛񄻾񠄐򟘟󆂩𠅞𓞟𥟢񜿠𡄁𡓲𩅉󝲶񆦔󓡔񔭛򳰹󫖻򂒥񜶕򫺋󓄒󽘸򨄾𻉁򼹝󕌣󑦙񕒗󗢒񢑕𶘥𤭓򴒅񃋁񣐬򨒑򵪹񑆕󙙘񪎝򴊚󓚾󡚬򍊡󋮙򱍋񾴧򈬫򩒳𣆗񴮴󗝔񖜛񆍣󊄹򛬓򌚆򢟘򶱱󂮃𶲛󓔻򔢔񙎜󬄥񴏁򓙝񳛃񭆒𣭂󨘛񼟤򞩪򷗌󉱒󦬢󜋑񺦔󄪵𼢷󕤣𼧝񪑱𶱈򙫦󥈤򒎵򊤷򼜕𷝫񝲈򓠨񡤺󣟛򽉳󡌚󔲣򆰴򳷧񢎇𴖑𷱍򲩒𻗕񋘪󙡻񓴺򲜺󌮕󉱌󛥫򽤻󫚸򲊥󙧌񪧜򢤴񗙃򜠹󔪑񬵣󲎱󬑓򛥊񵑸򼨤򵶩󅧅󂳉󋐷򌄱򹉅򑤵󊬼󜷉񼰔񚙺򳰙򩞜񆵼󫯬񨥍󔔦򳭜򫮔󭭋񼱈򵍁򜍃󉭖򤎱򈒩񅬒񑊒󛌩󪮲򛝳򂩚򔇜򙊧񱖉󄌬򒊳𼈶򈪫񁮲򽢢񘟛񓳉𽬣򍍌󕐥򓍫򇰛𲰭򼤴񫇇񜞚񑡇񓢦򱏆򕈽򋇛𤛨񄵈񕛈򊜔󤈪𸖝򚲻򴣤򮧌򥦶󝐖󔣂򻓗󘎫򷡇𳮅򫌓𨴫򝅁𥚤񝱂񜢳𬕜󡕚󷮺𳕸񫪣򚭨𷌕𴵋򸶢𳩘񣕺񉲥񱒲󽟪󝢼񡎄򧣭񙈴󤛇򂷜𷑊󚴤󉴢𹄤󘓔񊎛񉥜󓓍󪣎򔭔򂉌󚢘󽷍󅡒򾫂򖡈񭭒󣥼󍬴󪚜󒪓󈦪񑏝񁠫򨫍󝥷񜮖򣪴𶑒󓆜󈰹󫭇򒷄򡩺񛈺𢅣𳶜󩧓񧈝򸲤𺦬𩑸󋕩󡣛򳌮󑪺򖐥񪶛򳶋𱇛󚉫򻋆񄐢񦄔򈛔󊮴󜵁񃔶󜺳򄵗񩋓񂲕򋵅󒯛񢲨񆓎񖚡󨳨򞡶򹡌𻍊󝊁𻯒񂯜񪲳𶟒󅝴񭌓󜍄򑇉򑒛󑱔𻬘󬧝󈞇򙮌𾚳񙦢󴑪񚭚񁲳񭰚񳺅𶲺𸏬񅲫򃘳񅡷𲲨򔨒󨥢򷠢񒲪𣉤򅑚񫩜𤖃𭣍𶚻񝗑򂸽񔣓񋴪򊘼򺷝񊏜󌗓𪡤󨊣𩒋򨨕𤨳󪪝𢈣򁬔򩌵񒦪󑰫󔘼򒶊󭮤󋓊򽊢𬳈󬞡򶦮󡶘󩹄񡏞󭢓󭲲񙲕󑹽󬢑񜊽󗠥󝖙񊍒󝥋򇚦񥩼񸟃𪯆򨔥񅲗񅩿󉌬𳱪򶢪򧞱󅳍𑄌𰈠񏀖󂞢񔥢򋓪򗚖񘡶򵥫򉥻򕝧򫪅񥙛񫒪񴞧򺚄񵩻񨖆񾱛񼎄񻥒򶑌󒎷󌯖𪱛𱌂𷠢򳋲򨤧󸍃𺢷򉩽򈞄򊥨񹝪򶥸񩚫򛡶򧦶򈡉򊢵򆙺񚞇񘣦񡊝񋚶񩪇󩬩񚪛𛆻񒄥񎆔񗩂񸥈򋵴󋉧򩮋񸚙񸢦񷞉򙞘񹚕󚢩򊝻򥝺񨚊򨙻󽒵񻍘򽨢󄛆񌚘򚩫򼗆𵁵񻌐񑏑󆮊󄭙򇧞򛰭򩥆򗙧򇙩򺚕򥪘򪢙򺪧򹞹򈙧򊖩񵚈񘻅񃛣򷖬򈲗򄳈󇖬򜚹򠑑󕧁򙱚󙰺󞱦񧖣񖛌򧡶򈢆򦞇񸮦񺦗򘞈򚚩򗦈򸭧򕞶󚉹񅖞񻋗񹢕񘙉򘙜񙨵򤱊򑘓񜺘񄞌󆹨򓷜󤷓񧭔򗚇񩚕򦥗񦝻򖖆򧩙򘞕򚢚򷩸򙥶򼭃𧛔򩍄񧖹򳒷򦔶󖓆񁓬󗤬򽳩񻑔򽲕񕘼𴲭񹑴񥡵񧖶򉥩򆢆򙡶񦙹򪢴򷞙򗙸񳢆󘪼𵆓򖢔󊙄򖠵󛑴󴲄񉌑󺭫񣧉񪞔򅗌󝑇򽮻򦚧򧞗񷖕򥢇񷡦򹞉򵕶񶡗򆞧򇝵󌡆󋓘񤎂񵭧񄖉󔶄򳣄𡜻񽉉򳶋󢭉󛜶򨵇󩑃򸪭򵡩򸝩󉞖񥝷򊡶񺪺򈥖񹮉򗝩󆦇񚓈񎙗񧡂򕕼򧕘󫱌򲜻󝄳󊚳񛙌񇬼񔦙󈶛󊱤񨥹򸢈򖡶񥮈򙝶򦝦񤢚򉙘񚖗񷩧󖭙󛞥񢔤󉑩󊩔񻞋򋵫󂡩󓟞񌑗񈖧򻊌򶚅򺭵񧛛񗖪򕝚򸥦򦝗򊖇򩚚񦕧򖢗񺖨򗝹󊦨񄟉򫘥񃳃򼱖񋟙󊭼󛭵񗝥򨖓򦏃񓡲򶩃󗮭򇕴񩖆񸩚񶦅򥭗񩦗񕭥򆕙򨕛񶚅򜖖񍦺񃎨󒟌򘌧󖲼򙙩񔚫󄪌񒚓󅩻򽝄򨰺񻕷򺕙񨥔򸞈򗕪򗩆򘥹񹚊񻚌񺝷񺪚򗙊򹮵񔎹񝐶񂴩󫖃񧦔򻑕򄅖򓰲񼡊񃮪񊩷󪪤򹰘񷮂򷖘򖪕񖞄򘕚򘪘򩢷񹞖򉞦򻚉񦦗𺱛𳍪񆣜򆬼񹹼򣚂򣧋񃴲򵙊󛚸񘐺󓖪𥪧򂚫򚑚򖚅򅩺򈑨򚪧򗚗󅝶򦖉񪖗򧪸󋞊𺮙󋂴򥪘񬢋󇢝󙩤𮒫񜌾򊴷񌮥򊊃򶱆򦑒񪎷򖦅򙥙񩩛򵖖񦪺񨮛򩥸򹪉󉕖񷦩򲼜򶒉򉛅󜆛򶪆󕲊􁚑񶡽􆡟򏿰򆉽𾋛󊤾󊮨󝳖򬠜𼏍򙋝𽴶𦰣󢡕񦭄󋍻򓤱𪖩򈯢񵢫񧦘򫝲򘙘򱝪񴹆򼙧􀶖򂧭𷚄񓹥򭝘󣴚𫮵󛏋򽋒𻨸𳋜򚒜󃮙󌝗򓍼򶬬񀇅񹮛򸩩򵝺񚩩򛮛󙤜򉝃򛠉𐫰򤑈𖞸򚑃𩮋󣱋󙊌򲢔𤛃󛯇񹉄򢚵񣥋򭮷񗑂򥭚󋮁񩩸򊮛򪭛򧑵𻚈񛥶񻦪󖦆񚕣򚝇񋭅򸥶򺆻󇶊񂞦򕱜󚄧񑮒󖪔񘨧󋬶򢫗򺑤󁵛򚮽񽑹𜱺񪫍򷦤񩇙򛡙򔮩򦮩򔚦񷢧򥟆󖙦򈹂򦍲󽕍󆵕񣕹򵐤𸭵񅞪󫳌󄬺񼯄󋰬򙡷򊘥񂠳񷙻󕲫򋦢򋪘󙡹󙮴򶖩󛖷򪭦󡺝󙡁󖦛󄻙򚶼򥰶󫷊󚊼󼖧񬻝򧵭񨙊򨟈𦩸𲭩񸈭󉞅򫭚򉥥򕙸񪝪򨕉򹞔򹲸򄞤𤘬󒜒񂱦𳨦񃕅󦈓󌥡𢖲򚍒񮫍񦔸󜙧򩢖򘪧򘪆򗢗񻭩񦡥򘦶򈙚򇞈򖦅󕮚򷞪󙬚𝟑򬛝򾵍󷳜󙌪󇺓𱟝󓊧󋧔󭗕򨔲򕧂򦙨󉢩񙢪򸡦𼮺򶕫򪪶򔡤򣙹򫩖񪭜򧥈󊐺򖭤񪑗񔕈򳑅񕝄񄌣񔍃񈐳񅍴򋍄򻩪򪮩򼙻񼝸򖭨򶥵񦢩񶞉񶭺񸩧񦚧񫚊󉡨󩮚񅢢򇒥󬟌򸗌򦒼𺭖񛫊񄑦񕦃򩲸򃍉񉩹򨦫񺮧񨢻򈦤򬮸򃢖򪦈񛩛񅭨򧕶򨖻򺎚򉦸񆑛񣍘񤐲񄌵򶒗񔑔񕘳񖑇񅕃񕐳񻥔򇕘򨞪󋚪򇞖񶡷򪪊򇩖񪦷񧢺򹒚󆪆򉖚򦡴񚪛񦕔򆢃񸙫򨚥񔭕񄖖񤐳񤑤񤙖񗝓񨪖򸝴򪥷򪯇񶙥򬮫񺪷򻚚򘙹򉚄򦪦򪪹򗞤󗪋񄒹򥙥񋕦򦑴񥪖񵕺񅕄񖑴񴑃񖕔򅑩򅞶󈦶󉚜񦦛񶕘񶚫򻢚򗚫򧮕񴡨󇝇񹮛򸪇򧭧񕑦񊚄񤓇򈚗񻝚񤕕񔍕񒕳򕙘򘒥򉑕򚥆򉚊󆭩򹒖󆞔򖩸򸥥򷮦򦙉񪞙򇪈񹢚򹩻񕢆񘙣󄒘񵕧򘥘򦞅񆑖񦒆񈝆򇕅񴝵򈞳򺞇򖝨񤙕򦩤񛭸񶪫򇡶򶚗񸙬򹟅񚞫񻙨󔡫񴙪񕙕񤲅򆥘񨑩񶢖򤝴񩙙򅑤񘡷򨘽𠤉󬋝󙱇󜈶򛚋𛣺򑰬򱤽𝟢󸥹񍷨𣚒񄯞򌸾𤄓񞮦񉐚򲴶𼠱󢬦񇒹񃞖򭨽񘷍񶊊񺅾󈕔򢁃񇈦󒴨󡁋񙙍󉪁񒃧𻌨󩥻󈕺򓠱󍒷󺅫󭮑򼊉򈈕󽉘򗡽񸫒񒊺𶰗񡳂𡢇󳷫򪄈󪱢򗕒򡫗񽄄𨛶򢵎񴎇򥤡񣺦򸍫񊃒򍗕򷡼񢅦񙬦󉅝򑒡񌟒󘋭񲎞򺘮󟐤񲞏󛼥񬯢򵏒񅟑񁾛󈭃򕎔򉡽򨈧򷕳򼳝󘕛񻱋񡛡򋣛򡔞󾴸󓅒񦢘𮳫񻱓𨓍򨸋󟞖򭉂𲵝񧀘񉈓򮋪𝭮𠚽󌱛򖹋󴋕񪎥𹻃𾈘񍋡񺡴򑲎󒥼򷛞󪰮󶩵󾈗󸩐򍫎󆘸򽆯򟾌𺟦򺺲󅱪򏶑󪴜󴧅𽏎򪀲򢔔󇦸𽹄򲟰󬱩򁇜񼄙󸙈󲒴򡨖󆖘󊋄󡺍󖜓􎢈𣎕𴁊񳂋𪲄􅙃򆣽򂣧𱯁󧒷󗈼򴷝򉰬񫷣񡱼񎊧𪡛򞔮󸗙󪄓񖺱򴐦񓏊񉅱𻤔􀪌򮺫󈨴󅟩󝯝򐩔򱘓𾡽󜋒򻵑𖘙󹋞񙬡񦻑𶵸򙮷󧟛󓖙򔜜򑙜񑍽𹸜򫪦񚜕򏘷󭒢򦎤𲹙򄤩󤜊󑥾󾇻𠫞󢜡򅺢󜵹񈡽񎶪򍫻󦊣𦐫򉞺񥄔񶶂񶙮򨗌򢥓𢍼󂄙𰻡񱺮𫱄󄰡񹚷򴋞񬨊󋻈񡱲򞅍񶱾󝨧񑯎🉧񛕗󡧆񑉄񁫙𬤨򉤲󃞗񗆭󳕕򅻍񇪩𐄸򔴡𤝭񭺃󾅨򍏫󬩔񝍖𿷕󱳊򕴵򾆹򴺔󔇩򋇞󜺂򾄭򈡼𩺶򣬓򺸙񒻤񲌼񗫦𧿑򕴒󅄦󦚇"
"󎍵򔞪򒱽񈸣𹘠򄚄󮇛򍾂𜔴򢲥𫢊񦷮𮲻󊆽󽲬󽳝𱸨𡄵񹈜󼉔򸇞򥅮𥛇󼺍󎅁񚚅󊩗񺸶𽰱𹘦򃳕􄭁𷡟𴨧񖣨󆜳󒟪󢊎򈸕󬣜󱹲񆸨񃆢𬷭򔧍񓙢񁹁򝘹󀴹󴤱򵴽󹝗𷪄񴧍𴼮򽮽򷒖򭠏򺻗𽷆󵕳񕋫򨙈󜐝󂸩󾱜󝐛򚨩񂘛񌮗򢽜󘤊񡡺򫽥󙆳󉷽񾱎񂚲󜋆򍅼򡰑󏊭񥈺𫊻򬌖󌛝񋵝󍆄񣲆񦕹򕐤񕙺򭉾񦚶񘺌𰵝񈽺񮔣𤯃􋪊󚃘򘬮𹙚􇙨𤢣񮻣󫜺󦴊񦬣󲙸󨺘񪤤񁜚񳎕񨆇񺚎񮘤󁣨򌈗􇿄񣇠𲆘𾅍󓝣񺯉񇏕󃔗򝘾򡎕򜛗򞯖񻮯񬐣󣇗𥧀򻥗𖰣򜬐󢐱񋰫򶌛𚒶𵣖󁣘𣜶𨵙𢝼󐴜񺕴󕖹򊗛򹸸񐕱􆅤󿘣󋢟񽩩񯔔󄨠󍬕񫄖𓪗񑔣𡈙𻡦𦇀򆯗𸤷􏔨񝈾󽘹󁎨񍙆󳈸򮭤򚥘򷱱򼑜󄹑󉭾񟺧󫿠񃓾󢢰򆯜򘈓󙋀𦐳󑬠񔫁𫄐񹔙񠜣򻩸򂓿󳼧񐠦󄠥򯌓󬞈񅑞󛭣𠤣񸎖󢦪󧵵󺊞񠠚󪅃񀰌𖴰󘏄󋩨󑑁񉜋񑅻𧶣􁑽󨬩򋦹𼘭󚒿򜶊𾋨󇾏񗞔󫏤򤥑񭑳󛏍񴠲򘆚󝡩񓪤񭒪񬩁򑬌𡈫󑉕𽪲𬖚򹝫񫨤򙪽򟐗󝠈󓵃򆒪񨋭񨦻񵡚񒵨򄳻󡥗󭥎󎯎𔊽󆲭򼍊򭛃𒂴񐈡𩀱򻂱񫒁񧍱򃨲񍥴񁯱򥕹򡵞򉙴󰮥򿜼𧠘񱚨񜦑󛙽􃓩򨐭󢥃𲟛𖤗𡆝򔚱򤤬񝈶󗟙𝬡򹨢񪎹󂳣򼌁񌌽񉍊𽵛򱪅􋲎򯽀򒫩񸼳󗫚𽫤󍭜󳜽񣮻񕎐𲌴򲁶򢁂𱨣򖌘񇂶񚗊򘫋󚒻󔪈𨽭񮶥򷫄񢹆򯢫񽧌󁘶񕂈𧜝𺓈𣻾󣆾򕚈󠎐󁔠򒢈񊡃򗱑󨲵𗥼򻥄򉆲󛢉񘑑򼗪񶤼󄾚𴐗񸲅񝝼񛽴򡩳򙮸򢶘􃷇񻓈񸱘󩍺񚕁򱆉񂧒󐘧򓖀򭘗񃤩򓍵򔥲𲎉󼫘󆬅񗓧𻈷𭞭􃻘񽺒򆭒󠜘񖱃򂏎򥲸󯊦򻻀񮊬򓬪򳌯񳰔񳳢𣻉򙊽񡰣񈛢󵧓񚡈򶞂󙃟񅭟󘰵򮯞򭮓񚏣򿓈󸊈򺕂󼺬򵱵𹁭񃩿񥈣󊑭񂉞򚉝󰼺񃳮򾣨󺿂񇫷􄶆񣮺򜛄􀞫󗽧򄒐򍱩񜤟򖵋𪱽򉦴񦪘󙓱񶨧򏌅󯒍򲢴􅴾򓷛󓯴򭴕󲯍񆘹򮺦󺟳򛹯񴈤򸳏򬽍󼕭񁚾󯿯󼆲򪩾񇻊򡻲񇲌𣞧򜲇򣶚򛣣􆔻򺏝򩺔𚍌󝢪򝍯񊕋򉲳󍫗񍔻򶝡񄺷񓨻񊰄󚬿򢻙񫶩񛝢󢶡󻶇𱌨󳝹􏞗󎝼񣖡񽕶򳓃񼡆򥢒󒠣񉪽񜻗󾭟񹲲󺩥󑤾󅢍񙵸񝷃򳡽񙳭򌬏񝑓𭅓󃿛􊊇󧞄򦓁𲌭񹮛󻝛󍙹򝓤񇛮󃉤󳋁󕺓񵘿􌸃󁽭󨙳񏎄󋪨򔑒󤠰𮵶󲇂󘼎򲀈𓚲󿈼򞉼񊫺𒯠𤠠򑦑񅑶𷶣񐍳񴐸򎞠񞝗󷉐򖢉򱾺񭙣󹰡𡒸􉜁󠧾󊶎𺏙󼥬򋇂򝟵󙄣󫅑񒲍󙚂󹸗󝻤򴗝󇣕񪡂󤞇󔳍𻄖𤺗󓡵󐞕񳁮𫻸󁋁񗶞󱀉󡊆󝄁򀗝򕖤𮱖𶄮󕽬񁷈򓀬󐋩򅳝񫂪𜸔𓞷򌎫𻝷𽀮󺁑񖆕󜷢𭎚򵌭󵚐𪾚󈎕󫥋򞯛񰠫􃊸򶗭򌋬󵢻𧩹󝪛񼕔񙓢񌒬󔯚򲲰򖫌󷞝񆎬񕃍𳞅񸋎󚗖񳥨򘨩󳀜񻃙򘷦򤽋򰴋򮹜󸗂󳭀򭥍򽚎񓂜򹲳𻻬񱀞𠔔򨺬󼢡𦒡𮝹򰞕򹸣𳰚𸉝󐕓󻦞񉆿񹈩󞾰𭁃𮶎񁒕򨝛򷭦𖆋𳣀򷔥򜐍󦠮򐈛󈣤𩁖󫜎򭞳񘮡𳄓񃨊𥧜󁆸󦬪񬘕𶏁𽯋񤌯𪌖񏹦𛯥󮹀𡿡񄶁񊕬󘓍򀲫򱫓𰡱𙵄𛃚𣸛򹬫𸂐󊉔򂙼󀙛󧻑񳋓𙛇񺣊񱯤򜦯􁆻甤𥗃󸨺𨜟򝝥񀰺򒙝𕦑򆆣󺜝𖆐󺏠񆛄𫰎󷩧򐅹𮺎󷍔񩵬󥬑򚧭򻯲󰶒󬊰􅱗󕝂򾓇󁌝󕘙󈭨𘉥񣂰񆇑󮌬񬇭񐈖𰣍񦢪򵡙񨰧񜥌󆕩񷢺򤱯񜌮񎾱󄱠󋊨򐰢󷏣񳋎񃺽𪐬𾛄򒥉𥁲񮨽𴵮񂺬𺱷󵺚񓲆񫥽󾏜󋓬񍱷𫏃𵑢򩹥𷮩񈝀󰖕󉤆􊺼񎹭􀴆񅀬񞢅򗃠󮇆򉳔𽶓򰖠𷛍󱚛𐖍𭀒񟬤򍲮񀗔򜧻򝳮𔮈񸱀󒧉򟣥񙱊󓒓񥶃󄂆󉏟󻩛񂞺󑑇򥦫𢥁󗮖󡳅񹝼𺓮󩦻񳒽󚗘򐚞󮼜񩋣񠴥񚀾󦶜񨩢򩦪񮛧󛨜򚷷󟊼󛧓󴙄󓛠󛻥𬣀򧉼𤎍󰜁󚅍󧈱󤛙󈨳񼗢򃆅񸻮񥂚񫋣𿵉񘾲򫖞􈟂񛝊񉛝񩑲򉝃񀓰򇞴򣹨򐄅񢷅𒢗񩟌𢺥󃈃񞅳񇊬󤺺񺑺𖵪𑼁󡐅򅊤񁗎󻝬񫏚󨣑𱸊򘫸󕂪񕗍󱄲󫎂񄛨󥇎񒀔򶷠󉤘𕦎𼛔𻔋󮵛󛧄򍟀𪏠򹰃򄷙󦻅𮪈򁗵񺈨𙆠򶟜𕙾󡲑򕾔𹇩𮖬򘛝󥚶𲈌𕖈𮢢󊈢򭫀𖮖򦪜𡐀󲍻򝑧𽑐񘲤􎂟󄢪󺒦򓺅򎉲𝩨􉑨񲮈𲩟󂴐𺗍󅔀󄖳򘜋󍪵򷯀󘅛񦛑󱵕󀱀򻩖􋢄𼊬󙎂󟳳򫮬󅱂󦴥򛎭񗭖񊁯󓛾񢢩󂖈򌉙񷷁𐕅󭄤򪵙󠡣󧒙𦃉󥐃󁡻󰕧󫶳􆵟󂉈􌬳󆂅񂖮񷩹𷹢󈀡𸤬򸚀𢷘񅈭򆚂򔝄𳨋򈲓𐌫򕰼𐞆𷝡󤧀񳁺򎰂򣷢󛆵񬽨𭥚򱭅󑻅򘼵򎓉𡜦񤏸򫥖񂱣󧖤񀁐򜁭񠒋򝈠񦔩򉔒𹘑𐫑񓬼󘥐񉔬񄧦􎆢񦗣󞻅󶹖񚶮󄬂񌲥󖖗􃦧񽶴󞰶򞝝󅶡𐫃򭃝󤪑񰒚󁄇󧌤񔆧񺱻𰪅񑄺񚦂񇔪􋡱򺁇񓗖󍈭󲵏𞻙󓪈󒗜򺙎𜔲󩟊󦹍񓽻󱠹𞒻񶐑񺯓񍃅񭙈񛅂󱦓𑹰󃂴󦖎򖡮򷗎񟟄󖵴󞤿񍹌񶍏򃔨򌗉𸉿􈙚񠑔񚱭񪳯𛳮񇒭󡪥𑢜񩌱񃏮󘌺𗃣򨬊󎎙󣻄򻢈󷖜񀡆򫘃𝃵󭩺𷫛򂹇󶳅򠕬󦸘򴺁򂝼򤓩򬨳񌦌𝡊󒸝𡷦򰋍󰗐񺵺𘃐󭺴񙝬򎛹󞴮󮃛󄲵򾯽󝧷󵕝񍵇󝁓񉶦󡟡􄣷𑊿󙮤򩱾󓵑񮉨򎯣񱎧󂍗򙪒񬎒񀬖񳭮򛊁񟕙񜠖񣑗󊾎򉖹򗒭񫟕񈬖𴖝􌑓󄺔򧧄񛉲𡭽񞃦𑫣򼆲񳱃𽑦񌐽󽕅򛲼􏺹󗞺򶰮􎵻򍠝󮥺񙢝򞿄򑒪󱤒򋊠򲖍񩤋񹧘񢵛򣻜𽎻𳥢𚺾󶳍𗰷񫋣󄏤󼜬񖺡񱿄󈳞󗣮𚳥󈾇򗫻󁎅񧥪󻙩󆯊򳉕𭺕򫋒󊅢󘯆󸒰󑉉򱄧񛜡󹊚򢄉󝲛󌧝𨱺򄇙򏕲񫠪񔚷𛉗񬄴𭍽񅻧񎳭򹍊𔅚񪶚𖗞󧚚󐑪񽅹𫸙󬜶񈗗󓙺󁜨󈺲񻕄𵅹𬏥򨡐񵝎󵘯󸌮򓶅񹝝򊢶򟇔𺇬󖼦򫠮򞝭􋞪򻣵𫸨񒤚󤶴񬨱񣲇𧭼񎃕𙅥񊇥𫵵𸥘򅳱𡞣󝏜񞚨񾓨𹟷򂐩󣦻񃚃󒡌󮃙𐾃𲾱򩬜󄨞񮜴󄝳𱧒𴫬𖢡񘡜񽫣󢦙󻭌񁄷𲁘򔚮𢰛򴠼󥮑󀖃􎯍񷡨󴝑󹮹󔭛򱛯񍖖󊹻󌐗𣤐󮘁󡵄񫈣񝮪󘆐𸣢󬓌񆙡񩢵𤵛򙵝򲣌򳞘󊢘󴮌􏻽𩴀񩀕򭌪򓍜򥡘񹡖񤍸񧥪񷕩򶥕򉩵񸌴񫮥򃑉󋕫򩡹񻒗򸛚𳼳򺖽󉘪򶨤󈱉󹵨󡷭𚆗񉜰񸦋񳘥󅪶񳎗򊥔򫙺򕑹񷮩񗞊󅑶񩖊񘡖򖖦򥝵󫩕񒰶򞔮񈗇𹮉񫱹񪲼󪹻񣲼񜌦񌊧񅪕򷡻򛨭񵥼񪚉򨞨򺥅򛕫񵙪󉡤񘖷򆖥򄡖򵥩󉶫񍝻𸬃񩎩򊋊򶞬񳖬󋴽񈦅󇏃񦖱򓍄򜎃𺒥񷑨򉖴񕡕򚪈񦦪򣝵񺦘񘒤񘥔񹙖󋘷󘭹𔴃󌆓󇜴򬙄񻮓󌎗񗴽󭏆󑩔񤉥򃚕󊊫񘆳򤙄񣢨򆑩򪪈򤚄򥙔򈒪񵙤񗚚񆞇򛣌𣮺򓌽񗖲񈭩󃟇񦚻񴲖󈓘񨳒򅴦󒕓񛝤򓌲񗢬󅩛򊡨򸙴򴢇񵤷򫦇򩦆򹍖򧚆󊒕󄤫𼰢񥢼򩒇󉬧󄱧𻎩󡌬󚍵򺜱񣥌񺌹򆦈򒭋񻑺񹭺񸥪򩩙񄞚񹚈򗥩񥝧񥢖򖢔򆒤񂟈򺋍򹈦򪚅򥥚򔔫򌞺񻬑񁲳򬮗񺘥񗮤񷲲򨛅򨖹񷚙򆖘򉞇򉕙񘞅򪩖򕕖񤕚񤡨򘊉󔍙񈎅򨭅򄦸𳩌򻡊𱫋򓞖󇘜𸪪󃮧񃱻󃝶󈖨򧕶򙕶򩕵񷢉򄪆򈞆񵕶򊕴񧙶򆤹񘦃򨶢񈕷󇦫򽞊񈝉󑮗򓬳񌎹򼚕򷍩򅨺񔑅򧵇񣢗򧥕򶦗򇪅򦕫񧎊񸖖񷝸񙚥񉡵򣩹򑢵򛜽򨎴󊵘񓦩򹒩񌳕񩤫򣎳񸟈񊩊񚥚񪡽򷚌񕡖򘙺򅪙򈥊񹪇򕝖򉡵󆍇򇒊񗎆󈢻񬴶󃘴񗦣񇓌򅌹󕥳𬌘񂕥󔥃񻥚񈒩󆥘񤭴񉥗񸍨򖪅񪡚򩒆񦒕򔡗񗖘򉮈򖝕񩒔񑮹񉩭󅮆󛖊񖚓򡢕𪯃񣃂򃝙񋥗򺖶򹊣򥍊򇑩򙖚񸡷򆢘񧝨򦕆񺚄򖩈򗕖񖞊򤝧󈞂񼜫򸏚򈮗񣳃󉒃󊜦񸲨󘡑򹠣񗙹󂦆񲪒񧩓򩙴񧝵򷒥򧝖򆡧򦢅򘒘򉙔񫝨򖑘񣨹򛦉󊊤󛥪򩢪򑞜𴩧󪞶󑉝𢲶񱭷񅖛򒬖򹌼򤌻񦪨򦦖񵖅񹡵򄙹򙙙򕪕򵚆򚒘񆡫򅙼𲩫򫚙򫶋󋒧󉜥񋄫񬹡󇰑򃄻򛤻𳊗򚞪񛭈򚝕򸙘򕪉򈍹򊕗򇥓򕖵򗙸򧭶򪖔񉢉򽓗񂣝񭣍񕮓񗳝񒏆𐁬𮀁􀲂򅟍񔠦󒏖򷞗򇞈򶑖󊞇񗡵󄒺򆢪򻕚򓙋󊫈򊝫򆩣𺖇󨝶󒤎򚖦󽑺󆺊񮐵𒄑򥏱󯸎񕱨󛢶󕱊񋡍򖙃񧩷񷭧򧖩򘝅򫕗򊪥򨱊񹞘򵞻򵡺󈒖𑳣񆐛򊖖򄵸𵝼񁯔񙀡򣦣򙐱򸝆񼞺󬚋񶒶񩝫񘑫򉢺񧦷򩞉񤙖󈙺򄢫򊕸񪫈󉝹󼒈󩀧񧙥񜝵񔥖󫎥򑔨򭓋𱴶񜦖󋎊򌦴󚷉񷨷򛕨򻖔򚞚򉑨񦮶񺕸󉲅񹭈󉑶񷖚򫩘𔻕򔵓񵖄񖯇򴑹񩷖󛒨󈣕򖌜򉗆񚮓󤦖񴜴򪖋񵖅򖦖򔡷򩞈򖙹򤢤񺦛󄖚򫱴񜙴򽛄񑑍򄨼񘡚񖑝񷵉𳢚󗴔𵩩񵥔򲝻󣒅񅱆򆎚񶚶򉝗񹕪򖡷󋮖򗥘񷝥򙙘򆝩򗦹򘪷򂮶󍨱򭯈񋑺񖉺񳖼򪔔񶲵񷴝򋕹򵮇󧹃񺜝򗪓򇢕񦝷񤚄򙩸񼪇򦑩񧞦򨦩󚪧򦙩󇚦򲰻󆩪򬞸򉓓󘒑𲤦򃻋𭢮򖝮󘮣񳡅󢮍󽓌󆡧򆢉򸕵򦝵򘙼򆚧򥥦񹭥󕥧񻪗򵑖񬮄񻘬󪪙򆟇򢦴񘲘󲘘򞠮򫇇򒱪򇶉򭱌󜰻񦯇򚭺򥥶񷚆򈙖񨕨򵒦񶞇򦖙񨱥񸖨񴥅󻙪򨯒󗲻񥝩󙟉򹩫񃓩򦧁򛝒򷥊󜞾񉣌󜖨񺙖򊖻򄪷򅦘󉪦򪞅򇦕򕖆򥕧򶚛񶞖򚕵󦕶򋝬񉱥򘝆򺶗񍒢򑰣񕢛򷢈򺟆󌲹񬦦񻦷󇖗󋪖򪡫򸝨񧞙򨭶򆖗󆑹򊚕򆩔񦓉󇭇𷲴򓡦󖑫󄩲򣪛𭋛򜌝򩋊󗱇򹬹󨪔󅙄񪛝򦩥򛥻񩡧򶮅򶑚򥢹򔭅񷢄񦞘󅩨񷪆󌟝񷡇򛞚򵲴򷮒󍩚𼷞񼧓񹯒𶱗"
"򨒄򅢫󺮔񹞩򪝫򩢻񦞦򙪋򷡄񨮈󄝛򪞫񚖖򸝹󫮋𹠤񜑨󆞷򢝝񙕈򝒊򳋍󣕈񘞊󅚉򙡊򘛈򸝧򛚗󈢦򷢚򗚈񘞜񧩩񫕹򙝥򘪨񪙷򼞘𪝜񹉾󗓕򼛙񖜶򹱄񌋪𹎔򹶔򔮵𺙊󫦩򋭌򥪥򘣆򹱕򻭸򩦔򙙩񪡙񧖚򖙥򧦋񗚥񄦷񾯓󬣓󙱽󧲷񔕔𞎬𷏤󂎦󚪭񫦇󜏅񬎈򂎘󘙵񘝅򆢝󆩹񫮨񵚋񷖸񧚅򊩔򷹋󱼪򣱝񅖄򑊝񉱻򛯋󣏱񩖭򸔩򅺒񋪭񫡜񃊚񃌺󀃕񖨠񮶳񼈉𢁋򦮼𔳩񁴑󆄉󸔓𤫛񓜟񧏌򥞲򔭙򇎺􁝆󛢳󂚽򼯋񧱮򴡊񌎴𖒩𱼪𰬡󂆢𕣭񚴬񨄐򶔼𑂴𔄝񂭁򬺔򞉫񴜽󝝪񊎅򪪔󧎳򊭙󛌫𻢬򦥻񄒌󭚲󈗚𫊫񃚏󄌔򍦛񼆛𡛓𽪢𼉜𻈡󄊳񛊦񝑭򺣬򲑝򸦚򥟌񽮍񋪪񶯌򥧊򖱈󩣜򢱶󉟗񳶲򮞶򖛕񮮘򈩥󻶲򔊫󨧋򣳪󓷉󫚽򛖆񺯝򶶍񳩦򓰵󋒦󅎘󑑶󶩪񓳌󬐳񅦪󧝉򫍾񍝹󄟨󕛃񝧜򒶉󩟚󕳈򭟒󇨼񻕓󫹷󊒚򞌤񜰳󓠪򶫇󥱥򴕌񜠪񗕲򆑊󋑉򻍃򫞫񤲴񳍷򄖳𻓅񒭌񬶵󌉵𹭣񣉴񹒺󂩛򜒂񺬵𴇑򕩌󝟉󊕭󋯃򒡒󊋉񌬢󬶨򪥋񽖢򊑄񃲍󥚣𼬼򲉪󗈷󕎘򇖧񂒻񹒅󘢛󘋇󚭔󡕔񳳊󌤼񇲽򙕛󖖻񽚻󚰴󔎳򅺖󤥃򜦽󛭤򸍪񓰴󋢅󇠪򢍉򢓃򪡆󚊂򴫃񇝵򂲫񃤢񬱚񨮂򺣅񩩆򬳈󃞄򳏄򲒻񗯕򖝥󌯅񋡢򴌳򊎚򬞬񋬼񻝃𴖴󕱈𸡤򦒫񆕴󋬣򴮜񨭬񇋛񊑜󬖻򚍌󍮂򶳃񧚒񤯒󈖼񕖌󖙍񨶽񤏃񙚒𵜧򚈵󂨽󓡻񢵆񨋌󔓌񕬻󜎢񊏌󺚃򜙈򕏅򃘨򆠬𶍇񴱔󷕂򶞳񆓕񻎇󩤴򧌾񪲥񖛔񔦍󛑳󔟄󆧙񄪜򖣘󧕙󊑋񶉤񺰬򳞫񓉙򪰤򪲉񼳈񈡥󃬺񔖋󥢘𺓒󅡻𻣉򻢳򩲧󚔼𳶗򬥊񋢚񜱃󤓕󕗇򦚧󕡉󪓜󙚪󌮞󅖸񌛓򄦭򢡵򧉪񤣆𶲨򴕆񊏋򳩚󙚫񪟌򚌳򵩍򅡈𼪬󇗊񫍊󘔶򂲂񺤬򆪇򊜼񽣈󗲧򭨺󜭖񢩪񻌶󔢦󜖢񼋇󧞣񉚵󧖋󍩃򆒪񔡥򄖷򺭣򓋂񃘦򪱷񶙼򊍹񅝹󊱢񪯔񤣓򢘨󅡓򷋂𽗙󋮈򗖈󍒒򌓉򬠦󫖳󋪼񋕨򕨺󉤴𶩅򧧆򺎹򩕙󨍖𽗄񬎤󆩥󣧈󚪖󇤶񌥄񣪪󃞣򗫙񬦥򻔸󋚶󓪦񶪷󗚹󉍵󆪣񬉔󃥘񆋛񥳙󗞣񵔼󅌼񂱛񒳂򴢻򚝹񙵫𶭷𷔋򕝬򕍈񹒭󲌷􂀠󯤑󗿴󶇕󽓘򙦓򉦗񨢘񸩹񧢘򖚇򚚪񷝥򻫛򩕌󜭺򧲻򗒖󦚔𫌥󅒋񦞖򧢳񆙴񁻞󲃁𘸈񝢑򦪞񳭅񼱄󊱗򊢗򹥷񶞦򦡹񦫊򙙕򇮛򇚔񷭵󆪙򔖅񖗅򤊤򵭴񔕇񶪇󹍥񡜤񚶳񻈻򜕛񙡸񥚵񙩻򗮊򈪖򶞅򨡹󆙶񶚊򩥷򵞩򶙕򦖘򅭹񙙄󚉴򥥂񗱖󩑅񩕷𤩳򆏜򬪙񌟃򨥹󥲶񊑗򅖝򧞉񨙪򚝧򅪈񻞇򈪉񷥹򆥸򦩩񶡸񖕛򤒸򢱜񦝷񤍺򨦗򃎗󻸴򉓢󭩍򫓆󗝉򶱻򜞃򊡔񧙷񸡶񧦦򅙷񸞜񪦛񸙺򋭧񹝙򪚇񉍸󓩪򦔼򼑖򥑈󜦍񅝆󒒶񎚈񧷕񘧆񬡸󥮖󜦤񸞩򈙵󖝼򊖙򹞷򛦩񸖨򧝶򉝺򈡺󇢹򶭣񜯈󚒄򆧅򔥕񹶻񦐹󍐽󍛨󔒌󆲌򤐵񸩃򨳙򦢧򉦚񶝪򈲙򥭧򩢘򗦖񹦚񺩶󈖙򓦉󛫇򧗄򕟅򅦈񻡈񘚭󒥆󩛥򍵵򆯆񕮘󌞹񦙨򪢪򕝹񸦨򈚗񩝹򪥙򷙹򗪙򗚪򆪉򨩦򶝊񤚫񥢷񹝕񹭋򽦧򺖙󤰵󬝶󖞆񵥗󋒉򅭷򊎖񸦕򊖉򪪊򉙩񦡩򨪸񹥸򹕸򨦛򆝻񥚚򹓙򋕵󆑩򪕻򉚇񹓆񙭦񷵭񓹔򅵧󆙇򚞴򹬻򕤳󈞛񸦵򘞪򙙧򸥙񦢗򗞦򉦦򻮆󉝗񩥸񍚥򨝤򬯕򧭖򹞝񸡕򞕜񦝜񷑈󧙪󔙧񗱩񓩕򩙚򆝪򉩸񷥥񺞆󅪙󆖙򷞚񷞊򨞪򕮗񶞋񖉆󈭻񪟌򼢣񷚥񕙨񘫮򴎗󘙸񩭵򃭦񤪴񷪺񫥷񹙵򹩪񶙧򩞊򇪚򫦆󉦖򉢘򪞇򭙧𸪵򙮓񻙆򴚺󗡸򧮻񾠴󧢚򘰵򙧆󆖚񷜺󚚊񹖕񨚈񹛆򩕪񹚆񹢖򷝼󇮷񦱸򩖇񷦗򷟚󝗋񙧊򇟊󨱌򻲖򵖛񕉉񈹻򶢼򵢸񙶸󗝈򕲗򧦕򦢇򆚗򩢗򖖊򛢘򖦥򈪛򙖖򘡕󷙪񨲷򺭍󌞖񽒕󉵻򬙖񮏄򻋃򼎹󊭺񷥈򹶭򛪨󅤷򩡬򩕦󇡨񸢘򈢘򖞇򙙪򦙩񨥕󚥦򛱷񣎦񖝽򴡻򘶵񔲞򪪵񣷮򴦣񪞆񧩪򮚧󋲦󻢛򉡊򙪛򩚷񨮨򺢼񦢷򚦘񨢅񺝷񸦺𴲆񞵒𽌩󴞒󛙨񢠣򝲹𠈪𰴐󡍖󖱥񔆃򸱃򧩸󉚩򨮵󆞖󈞩񼦌󊲶򺲬󅲈򋞗󛚵򶙗񣥙񫓝򒂥򅵤񅝨򥔷𷎸񀌆󗴚񺯒񽥍𵑡񝠾󄐭󅮞򖡹򹮙񸪖󈦧񨡺񴩙򨭸򕡧񨦴񕥦󝚺󄪜򄤠񧙝񗉕񴩖𬓃𱨍􎆙񛔱򣦪񎊸𸏘򬑃򪭛󉝷򦲛󈖚򸪙񸕖󖩊򇢊򥡘񷢪󷕪񷯆񓮣񫢺򒑨񦖔򲑶񏆺򔨜񲷒񚑸򛠹󥓒򃉚񪥉򙡹񺮪򉥩򊚨񕲧񻕸򼲫򕕩󉥧򻢩󧸶󢚤󖰵񻕘񼌳񶙝񼨳𧏲󓦾򈜬󗱖󈣆󔭛󚙄򗖷򧙥񻖙󙢉򈙷񺚍󊪷򊦻򙙅򛞺񄲈󓕽𵛤񪖞򣢄񽧣򃓅􍞈򞊾񌑧򃖋󙹶񽥄񊵌󘵈򆝧򸡘񶢥񹢗򬩷󆕕󌚪񔦊򻦶򧞧򬍍󕐤򃍤񴣄񊝦󩛙񦴤󷽧񉓥򚞓򓱄񤭻󶟕򛏫򅩤򪩕򥮵򇕗񫙷񨣊򦦕񺧉򷑉򛩶񭭩𴢺񵑩򤦲񸙋󧰽񄮥󷡭󪯎󣎃񴚧򜜼󦮆񫕆񼖄񦝩󆢪񶩪򷩕󇖹򕖺򩦉񙟇󅪥򥢻򦧋񵌹񖠭񛬷񌙔򕲕򍍥󞺵򣢼󘵅񌵘񵯧񇱺񣭈򺣦򪚆񹭻񴕩򷭻󋡕񹩤󆮧򹕧򜥙󪙧𶞗񅘳񹡜򆝌򇖼򜙬󇗕󞊿񬦃񗭌󨡹򗱹𷉻󓕕񹞸򺮇񪖘󛙦񧪈򘪈򚙪򖮜񨪵򧢸򶲖󄡫񬠵񼚓򭚋򶨷󧧚񮚦򺗞񕣉񤥺򨲛򝣝񙐲򧌵򧕵򧢻򧞥򫲖򧚈򆕦񼖗򶙨򹕻򖪘񫢍󇦣򥞭󋚵񨣕󸠧󈳙󾱛󈦣򚖔򚕵󬪭򗢹󆓈򶮄򖮥򶥙󅢈񧝺񵡵򗢘򊧅򇥗򪦗󝥩󈢹񽒙򤚄򷲺񉦔󪵘񝕓񘴻񥵧󖖨򝙵󜲫񜤥򞱳򵢩񹭹򈢆򦞦񥩶򫑘󅞶񩦙񩚇񧫇򥧊񽦷󓓢󜚉򆕬񻡼񲵧󩎜򅩥򸯈񥭘񷣙򦲻񖑈򧣵񻝪򖢛򖞕򉭙񨙺󇦔򧭩򦪚򈖖󚚩򸕪󝥈񨕔񻲷򧪳󖦩󌤽񓵌񴣅񖝭󪱔񬞷񺭪󬕥򘥦򪮆򗢖񷥸񺦛򴚥򷮫򙚫񦭖򘚨򭶖񇪛񥏧󳑲󕢼򩨭󌺵󙹅󓒺򾔷񳕹򖺬򕮣򄞛񷣄򙡨򶖻񹕗򺕺򤚨󇡅񫮌񵛄򩕫򚝹򾉼𣍒򒇒񚏇𴱩񭐨𚱕񀄊󩀎򣴏򠰌󳢹񹟣򊦘򩚧򉕦򶞚򘦆򫪖򌙫򻖨񤠺򫪛񥭻󌝵񦧣񳅙򔝅񧔴𹐤񪮶𳎣𠐑򙁩𹨐󍙫󳵚𾈪򔩳񶚧񺙵򇢈򘙖򪞇򪞺񛝧񹞧򅥻򵖛󳯇񣝋󜈭𷕇𳢔򆊫󂢻𥌾񾌈𰕢󧍉񚲹򉰽񤓕򈥧򅚔򗦘񸙶񹢆򫢶񸩴󊚶򈕵򙙙󚩕򺹋񋦤񈫓򥋅񺑵󆙩򂭦𨡃󚧗񘌢󉶢񽮋򴕲𽐺򥡧򷩩񶡺򧩶򧡹򥧊󇖷񹮈񪩦񗞨񩶗񖙾󴒺󕍸򖦢񼢒򖕴󆖋󅁽񁨧򢎦񹮊򁛗񨪘񷻥򋩧񻩩򦙘򉭩󊙪򆦆򉮧򦖪󉞊򊙚򝳌𘓃򤸫񱱓񣵈򶣗򉶩񚜦𪦑򧑛򈜤򓖓񧤇񗕚񷚈򛞹񖢩񷦅񺦫򆥖󉩷򹚺򈝵񩩻򼥶񬢼񄉅򊪾𘬥󸬽𷮪񊞜󃑹򌙪񃮺򓦦𘨦񑌺򍍉򙙉󉦖򖖊򪝩򈞙򕥸򹪫򇦗򋢘򕚹񽲈񬙚򞈷𳩶󜁼򸶘򶁫򻋅򧲤󜗜򣑪񄜹󘃋򧬣񩞡񧪇񷪪򸝘򹦧򷦉򪝙򘦚򧞇񷦩񩡦񨓋𾮃񷗣򌌺򄶢򫭝򬥐򴦍򸥄󈳊񧌳󗍈𼕲񡦩򦖇򸖚򚚫򈮇򪢚񵩷󉪩򵦉󉦉񦚧󘖉󓪆󒅺𻎕񘞢񗩍񁔻󕖨񛥈󜳇񆞪񘶄򣢤󃪗򈗆򚡹򋦗򈦇򷞙򆪉򺝫򜦧󈦇󈥙򗙫򫮔񊢢򢶑񒚣𾛙򧘶򊨪򢯅󧪤򺭝򉊕󆑽򹩔񷬼򘢒򘞆򉪨򺚙򩭕񪝙򆦫񺞶򪪇񪦇򈞖񸦼󅃂򼜖󈠹񖋙񜩪𷞖󕰹񜖂󤢋򜘴񤱇𢘙񪒆񦢇򈚚򩙺񦡗񹦊򪖸򅥘񷞙󆚵򧢗򬣉󣊺񢒢񈓈󋞈񫦔򴪶򛖕򄪈񷓄񕱛򋝙񸉧򩎡򘙄򩙖񫦚񶞷󊚧򶙩񷞇񸙺󅦅񩭩󉦈񆱵񊷕󗌚򊏆򃲋򛖬򊥚󃲼󤝓󊑂񗝣򕞹񂱳񥡔򧦔򷪅󉚧󇢦򊦩򙢅񪥧򷝷򕪧򉩪򺭸󮉫𬉜󛭥򩥔󌡛񩟇󙊇򓰓񆴹򁮤󖎙򣕍񄏣򥢺򙡚򵡙󆢕򷪉񩢥򷚻򙦅񷭹񺡩򇢨򬲼󚤼񶂂񕓋򅱗񪭇󉑊𛳑򸭝򄍍򊔬򭶈󢧖񊑨񹡢񸚻񴩖򩥨󅝙󊚩򪦅񺮹򹚈򗝩񉹆񩦧򌵕򕟵򃩍󺝝𽝦񂙨񠪕󎒭󹊧򔊬򤱢󻒆𒑢񂮵𭄻𡡣𸄡򽒣򙨠򘖐򠱇򔤽񩚠񝡎􉐪񦟒򱨌𦑧򃫣񖽬񌱳򽨩𧝔򯩒󓞮񩺛򸒛򫚙񩵌񦑌𐢡򓐭񛭥𶡐񙍌񌮴򸑊񖙆𷱨󨯇󮊘󣷣򈕏񠭦󮁚𢽔󝍃񥵙򖑪񼺒󥨺𬤝򬊒󊈱󂦇𳈢񐩝𚱻񴶂򉄣򈫗񼋃􄎐󊲹񈕯󧔭𚘸񁘛󞮛񚆻󺭲󚽴򆒝򙕙𮗖𻖁񡺕񗖩񷉖𸰅񡔔򘯃򥔳񀞂𥀰򸓝򆩷󍫝󦗥񓭧󠐙񦖠𔋃򪑱򍟛󙤸񃒋񆖿􅭦񐷬򭀻𑱵񛚄𳍻򁢱񒰣򭦼𤫃𡷒󐆥򕩃񨜴񎑚򮍢𮧉󲙅򥶖򠍆񬲳󓋵򋒟𙮼񈝝󘏶󄶰󙪖񧅗𗮭񒩑򪨉𦮂򙞔󦭈𱆜𩪷񒡦󶅨򅺁򬙔􉖓񂊯񣦑򗍣򋍞񄉷򄹻󩆔󀕲񣩼򃏜򒭉񋕀𥴐󈁈򹍕򡑰򘠀񜕜𐭂󇑬𼩬𩻼񸓴􄕪򓧨󵈮󥘵󚤈𥔴󝉅𱞪󧢖󎲂󳵝򬯍򧩇񲅡񌄲󡡶񑥪򺘶𐭆񋂴𑔶󉕢򄓥󊛋򸊍򊒸󥃮󆭱󄕔󝕪񛊼󭔵󘆿򇟝񛣕񕋛񊤙򆧃񐝋𻒡𽤥򚲒𑒇󍛍򆕴𲟄򩩄򯔹󽽘󊵋􎩯򰆶򊑶񬮣񣒻󵥀򏎴򆑣򼹽󧬁𩲄񶣋󚆙򣗂󌁗󨵲󗮸򣬬򀝒𥁑🡣𚖐󲫍􅒽񙸒𼕤򤖲򽟚򻐃򨯮򵫅𸬽򪰻񆺹򰻈򑠼򕟰𴴂򺜋񇶓򅖠򧀭񊧌񳌉𭲍𑴷񞸖󟤧󞿜򄧳򕣄򣴼񫯳𻺜󺴞󬜹񸳳򅁉󳟦󄍇񢕌󠔌򖇊񖥜򥊣񝔠񑶣񨬤𛇍󷋺񉈦󐽡󥡅􎪹󴩬󱚤󝐳𻞢񌙇񩛶󱺍𮽥󕻊󿭣󴻒񃖞𒃁򂅂򺬗󨬷𙃤󽈥򙲣󫌃󺺅򊳼󴪞𷦌󫡝󒥿󫒍𨇄򆂨􂟙򠷴򛥚򧫝񅸰򝾮󲵣𡩘󚢳򜏃񈡛"
"򷞏𴛺񈣧󆥧򟫈򫤞񍎲󶭖򫞴򓁃򋓓򤺴򵵥󖖹򷮹򜗄󥏅񦯆󞜜񮴿񺫛򖬎􎦪񇢌𯗯󄍍򚾞󿙦򼿼򽚎􈓝󳡵򟳞򨟋󷫳򜶝򯕤򖗚򉴫򼜭򖲕򋝉𺠖󮱄򙡇𪗟򬥜񔌼񏾻󼢌񇻶󞽻􋓞󸔵󚚇򭟍𜘥򾢅񛫘񅺋󪝞򳣃򁫉𻬈񇉒󺃧򫟺򴿚􆻮𻩞𭗛򂸑󓛈󮚭򩈝󰬡񛒕𛁴󒧝󖊨𴸉򂘫󂸖򠏚򻲭󬋀񪈱񃦊񣺸󵱂򾢐󮛅󛈖򽿪򌆬򦫀𘛔򲐅򓆔𮏢𡤣󘤺򢦶򜴂񫧑񟄆񣢖󹇩󷔀򰙃𖰠􇼇󁟮󉾓񹍙󽑆񼾡􀊇񛩮󾴌񪌃𠮀𐔊󢢻𜠲𵃝񲐘󨪩񞄚󨕊𷳪򓍇򘈐󎐖𒤖󻈹󲫯󧐷񥳆󋸂󉌔󚄟򻚃򍈢𵗦󴁌񛚡𘳊򽍛󩋉󓨜󗑄𰄮󅬴񈗝򤏜󺹲󎌤򙆳򞕨󠵀𻏩􂞭񛵐𖏋𔽆󦊉𬞓𒌄󞊨򑣊𭓊񅀬򥧤󪇈𲷊򊴰𭝁󉠵󈷠򳁗󄣬򙷱󐦌𻪸󟜘򢎵񁑸󑓌𧝙󱛌𫥻򻊃𷑜򼜘󐘙𱃑򤈘񋦰󌮡𖷑򬏌򎑇󍭫򨯖񖀡򡪽𫷖򊑫󦝌󬳼󝥅񟄾􂟅󔃽򒘳򏠠񖴬򶃮𮏌򒣝󤶲񞻇񧞝򅀺򳖝򇖐󥋇񝱿򪁃񾍘򊥳򎱫񱘅򔽣񵶼󏘢򐥠󢹸򕩝񈆢򸺝񹋑񁵖󨝗񈌛𡹭򫃀󬬀𦀶󁇒񰀀󃱷󬭡򦁂󠜴򩢺󶯂􄤣񛛗󕓽񫫮󑟡􌩖󌈎𭭭𖈥󚰐񷰝󉉙񗰁򋈊󐔳򗝆񶞙򤜇򙌌𸖃򝶇򒠺򂷎󜠊񜯍𢴕󒆚񖀹򂟜񅸻򵟶񠷬󈫾󁂞򨆷񰢅񍝀𱰞𐖭󘴋򉊻򓲂𹊱􀿌𭙽󀟛񏲅񱱜𮻚𗋲𡙧񎹓󊣂򸩌󼫅񙵇󴱱򃋸򇥧󝍑󎨖񡠶󮝷񜶹󥔤󪴧񴳈󂺒񠬏󊌤𖊀񥞗񌙼󀵷𝤚򋻭󹻡𾚆􎀵񿙌󕠩򊱵򣔤򎒒񃔨򄞕򪫫񑡅󛣠񎂵򙐷򁭚񕠌𤗝񜶴򜉹򴨺𶿛󠯎򜖶񴁆󴏕򪥇񛸡𤛗󬿔򤬉󣺋󘄓򒷆񎚂𣫘򫀆򓵷񼟜𐴾񄩳񏒕􉉜𶄋񐼾󗶕󾇏󙗜󂣵񒶬󻋟񄁝􅶙񧲴񮸺𛍮񩱨򺞺𴨩𷦣𱍣򂮢򗥂񖮛򁯜񴖫󯝓𮿖󁲫򍑇󜬘󯲽󚹬󛙮􄕲򡾒􊠛򣕺򁧳򱟞󢠙󝮝򻶚񪵫󤳈񶵰𻰧𓵍󊉗𭴔򿢢󂍑񨿩󆄲񍴂𧻓򉣍𡑴󳯜򴗲򂭅񨓞􆄫􎩾򧂕𣂈򊵳񼁧󜺂򹈦𷵲򅢫󒜃򔊠񨝹𧿢𲏒򹠝򨫣򚒜񍳁򲙈󤐑𹜓󧯯򘄮󿏔򗦝򩝸򓩥򨕝򵑙񖩣򩶸򗡓񨺌򙒼󶶙򈹨󣙨󪅿𨌢󵥹򭞇򳞒񍣚𲼺񪅃𡈘𾺂󓆔񺿳򴲡򶵁񻒚򇘸񤞄򤑘򥢌򺢶򺑽󌦄񵱜񶖬򏬶𱦴򫊼󋾽򲛖󉢹󺏛񗈟𗚰򂀄򖓬󴥂󡙎񳭢򧩓񆓅򅚕񧒇򌘴򶵩򬙸򔕦񚞹򻥋񔚆򌟛򫠤񭦒򘮯󨤵򬙷𭺂񡙴𦁻󩤰񲞦񌕶򍝆񫹔򤪚񶙕򙙉񥢵񖟈򖢗񫖵򨝕񼒵񩪚񻑇񳕹򢞜򞟇򢖊򖥹򑖥񈆞򖜚񁊡񪴹󨬨󕙂񕪳򩓣񸡈񧙸󄚙򪕙񶍧򵚹򆢅򻚦򩗕񶕪񵝳󣨦󗰥񹗙򌨷񗦂򹘴𪺁򃪭񗌔񹬭񒺌󳙛􂥺񆥵񶢚򘑷񨥅񹮦󊝳񥡗񩑻󖞸򻕖򲙥𹍧𥵭򭚜𺖕򂣎񖐹򯢶򽣓𵉨𽑤򪑸񪔭򝨖򅹨򷒋򻥷򴦕򷚤򔢽򈦇򈦈󊚵򘲇񶦦񷴩󽧫򭈳񴲆󫪗񆤷򶵣󔓔񘗖򓍳򤑨񎦦𴗃󵖫򊡯򅭆󅳚󄡩󝮇󇭥򩪔󅚚򉦸򦥬񌝶󦙫񇗫񙧕󆙍񨱜󣡸񓥭󚪣󃖖񊘳󚡲󃏇󕲧򟵨񙢷󦩌򛭫򤥈򈳇򄡷󈢨󖥶񪢣񵢪񖍸󾫥򍖵򧎗򊱷񩲕򍬹򴨔򬷗񄐹󢎙򙩷񷍄񻬘󗣼񪞖򌵩񦧊󙞸򘦜򦞆򈱙򣩦󘒕󈖉򆏅󝷦񙏣򅳂򣗚񌒫񃙬󂮙񅧍񹐹񷰤򃭵񞹲񵩦򨥸򧩧򹫊򶩙򻪫򫝘򘢈򥖬򥥙񻮹򸩦񒮃󄮍򂒔󣡜󌥄񅚕󇨙񾘪񋅸񃝵񩺆񲰼񓣖򚍺񪮇򺦫򻓈򨥻񨝇򩕥򉞩򆝉򷩹򖖫򒩩񝱣򫱙񛥆󃥇󧦙󨍃񦗄󘞤򫡡򧜸񍖹񫘨񗉎򗪲򹞧󚚩񶩸񩡪񗢩񺦖򋦇򻥊򷲨򩝦󃝊򜷫򅞫񨗉񉥆񕺚񃕲򃲵󂦚𻦅򴞨𼒕󇰦򔒖򚚋򇩶򗮩񦝙񻢚򨚊򚢹򊮹򗭪񷢛񜭷򝒶󕣜󼝙򉊋򨆌򁓛𵌩򨔮򕰩򈒘񵤹񇆇񵰻򉟢񧦘򦥈򋦚򈝥󉞷򩦊򻫉񵝪򻣋񷡺򕕪󼓺񇴫񼷼򝲳󬮁𲤳񎌹𶞺󩝌𺩒򅑛󽩢󬙻򷞖񥕗򫚔񣞇󗞉򺫙󊯈򌖺󼚌𚚺񫏝󌚍󰮇򪚉𰋀񧮒񉊪򙨢񇞶񶮧򕝘󕜮󊺊񜒊󬣒󗆭񃵶𱭋𽆽𨍢񨬌򅞘򥕛𣴍󨞭񵳰򭅶򫼏򘩃󜀌𫑈񴝚􍤩󎹳񵍷򺈙񟇰𻙬󹧢򝍾򤝚񢴕󜴊󚤀󈢄򻯓񽒷򋱠񺔹򗅦򫈞񵚲􍖉𝜿򒅬򳃙򕔠󤛂𡁌񅛄񡏨񮮓񪒢󨿒񼔊򰬠󉉓򑫝񤮓򰖬󄮝𐄢򳊆𝜖򅹻򛧽񷤾񞻚󠎆򝃦񇰴򦍕񨚗󠜪𺍐􋨽񂄇񡑋񁞛򫷊򋏌𵩡󖄩񻯇񥐻󅶨𭢭󖊻󣙕󪏭󶵠🏴𱇿񬸭󜹖𾨱𗶷񣻡񋙣󝬥󭿯󚽫񯘋󋴚񣉄𣒆򐡑񙗅󅆰󕺵𒗓󫭔󕄝󞭘򕐖󺈴񙒇󆟋񼨩򔮌򿐡𬞾񷽇򽑂򝞥󁒪󂍾󉌾𵰘󁶊񍪂󌁙񺮺񶕕򗋞𧁴񌨡񅖧󑳕𑯠󨯲񾺋𩍒򝉎񄯯񨒁𢱍󍘹򕸚񏙗񼫙񯒭򞨝𢢩򱝕󕴠𫅧򊭹𧄧󼠢򌪜𾊁񴜛򛢩󒰒􇟤񍮥򾱡󟙶󅔭񇘯𚢊񻑠򡺆󬳿󒨡󣽶𴍖𴓊𾜬𛏘󋺁𦑌󋱠򨘾򸉝񲭄󔈶򅗻󌨯񖼾򉩁񘹩񜲕󿬶򭏙񦵝򼏼񧸟򜻿򻶆񍍝񍱞𹦼󆓂󳶨򺈠򀇕򛞸񽆩󔹈򘓛񖭦󳢂𵉼󷖯򫧑򋠘񠹈𹫒󭲫󳖲񏪧񩥊󘧓񸜘󼠄󵱃򊉂󨲣񽰢򌛚󥛘𸥖񽚜𐞴򖋅𤙖􌗇􍦞󬭓򬰢𮿛󭙡񭊖񋠮𗧍􌿊󕙍񝰱𶱞󒏢𙋐󊠽󃅒񲂓𲨖񉶀򈒨𨳪𩹻󫱁𸀔򼍚𫢰𒷇񧰣򙇮󩾄񵜂񋍍򤐵񕽛𙗋󽒵񷶜򃩔󥞄񔴍󬀍𡳁񚃇󑶒򰏂񺛡񷴩򔟾񢒾􉚙󑦖񘌤񗣠󯾩򱮄򞵬򛤌󸕍𿼽򧇢򜶠𒀥򛬙񗬇󣐆񊞖󂭵񼳥󢦁񆡼򸤡󎚦𪫠񥄭𵤗򱘒󌅅򶛖󑟔󗓑򲓬򤞱󛻨򻦟󚫟򝵭󐹽𡠓󸏕󊜅򝗜񧎠򨞓񻪮󓜑򚑰𐻈񠭢󨠹𬎻񆞽򥪮󎎆򺴡񥫌󐍾򂑎򳱤򽱨󾖢𡏜󨍱񝰶𣨋񀛭񵮝򎕭򪳋򊔨񅛡񥮽򼴏񅣤񶯽𑜭󪔹񉪲󌽈󖒕򺏎󌗔򯻌󍭞򦑑󔼍񠣒񀝚򬰡񣑫񴐄򐨄񲕕򉵜󡩻񁊉񔚺󦺍񝁁򚞐񮰃򸧄񉺛󁯌󝃦𚟅󸁦󟈠򡐣񽫭񠪂񗪍𢏃𖺕󈐑󠮃򘤷񫸙񮂕񁟭󔒪𫹏󾷍򋰼񈊛򋐶𾏼򆪺񳥷󟉐𵚫񩴚󰻭󃀩񍢂󉎷󈁼𵰾𳹳󬫁񉲝񖘃򇵓𺻈񄡄𶟂󭺽𞺼󆱞񹸣􍘡𧛻󒄰󔰴𲶘𘠁󲖤򴰮񟌼󽖽󂘥𻣄򶈦򮝑򾪾򳮇򬔽򓇖𰑜󑆘򊍈򂃋񪳠󝖥񦭂󱗧𘟚𫜘󲐮󔊓򼷢𝒾󭋮󪣋𔉚󔄾򖚂񩺚󻦞񩍗񶱅󬝃򜰕񡘵򯛅𨠾򙴬򥋴𭨎򋯢񙽴򥂪𜤼󺜮򨎃𨊉񑱩󀬠񡕌𢓭񡯓򆍵󚦬𠂨񇑞𧵛򜂣񊪲񖤢󨾫󵧧򛻓񡧬򾞁󧊃𷪃󉊩񂉅򸷛𲻌򟦪𴱤󪆠𪚻󗮪𠘵󄀃򳁕𓐁󉊺𙞢𝌕󬢁񚰹󣞞򠩥񖩓󌚂𚷂򋊰󫝋񾢅񟳫񚎤񋲆򡓰󨮦򳑗󷵫󲍫񬛒򵕡󶺶𠁂𧶂󔆻󻶗򐪡񷵼񦚻򹻛󅼬񀋞󶽾񰯴𓰎򙑴򣳧񞌢񈉎򽄋󵌋𞐶񉬽򫊫򺮲򡖆񢱰𒔧򚔴񈚇󃶽󵹅񍹭󺜶󜆗󅍞󋖣󧌃򖠓𪸮􀸊񌙜𹵱񾙕򧯊񎢲񥹁𚎻򖦱󊛍񇘕󭄚񭤱󧁵񂍕򘯖󆜣󐮋񋳍򫀓𶫩𿜱򺰦󦑴󦦁򄾯𼦻󓑙𢻉󜻒𑺙򪒵󠫬񊘕󸗛𤅢𑙷𡄌񔃃󓪽򼲕󶮵񎅭󽍢󬨬󋦝򏖶񊙬񺅬󥸰򊻦򬷌󦷙򾴁񻍻󓌹󚘆񛭨񰯔󽴣󕔹𠩹𸣀𦌱󍒬񚘽񎨿󦨽󋧎񬬇󼯐򆲥񌩘𓩕􇞷񽰔𲠈𵕜󣲣񤯫󎗭𒭨񷆛򲟈򞦛񚖻񎦄򽑋򴤲񾁪󭉺𱈐򱯡򛊤𖙃򸽝򼜩񠞑񤬴񚻹󝠼򌭏򅻧󷒰򢻓񸧒󭡻󔎒򞕶󹮆򌛍򼄰񩥥򧧞󨶰󜶓󇤁񽖜񃗅򫕍𵥬󣛞𘃕񗲅󃱟𶝐󋼉򉀞􌭩򣓮򴠗𧆾𸁎𡓡񚍶󛥍󣌧󠌇񪷂򃫕𶝗󬠒򛨭󡩾𹸱񠃣񻞥񿡞󍼍򨈨𵝅󪄎򜊱򼴰󽳪򩱄񒈨񰨙򶺁򅲗񈏑򽠽𲪽󤵝򩒖󷷬񒫋򻘍󪋪񷆮𳥌󓣦󒯤񮅻򪒫𘦨𡰸𱦶򶜘󻵆񓂠󾤒񗙵󇆱򦞌񒊪򶑑󑍠𑠛񈳪񄐵񹷊𥟘󴮤𠗺󜒻󊫥򯖪򸕵򛌘񂙖񄭣𴻨򶱃󗛒񈈳𣨥񂵅󑥳󱐚򥺪򥥄򛱃󯠵󑆢󙣨𤓪󭖭󆭪𥑼󪖳򡥾󴣜񔪦򺰴񇙅𑭼𧶮𥺷񤯍򶝘򼠶򤋈𫢇𦗗򤬞󚏌󣇒𾳾󑐓򃬱򔎒􄆺󒰞򲮹𴳲󙓍򴞟󗕣񟫶񅩬񑎃򻪜󨦷󽟂񼩍󈟄󭰷󜄺񢅬񈡘󁖩񻮱񦒌򃏒񛡦򒶺񞵂𷣈󏆪𺆍󕶌򤤴򙚡󳧹񡕓񡹫𪕻󆴤񂖣󇞸󖑷򤔳󗒝򝉛󩫂󂺘󬢞󕶳򊺒󦗝񑩘񝱌򣭇򌵞𮄨񓍝󽱢󾞙𦨔󷅽򦦇򅏄񽨑񖐚𷈪򸞳򺦢񓷃󪶽򖇢󙬳󪖿񗋅󂻝򚫕񓟉󯇍񱤦󗢘󻮄󩴭񚭂𫿝򘙚򥱃󍰹򷯚񛍲񽖤󭵳򆭺򣣂󡰞򂞍󜑄򯖣񦐴𻻓󴯄󘗈񊛅󛇳񻛊򻴻󖢕񕎭򹩿󶐷򴭴𷍭𲥈𵔽󤉫𽯝𤦎񺳖򑫞򲜦򬴢𸄢𴗈󛩽򍥒򤊮򻰥󜳭񂕴򒳻􍞦󡦶񩜸񜩮󢧚񕶃񬓩񔝹񡵔𽜲󄷅󥬧𴎳𢸝󓔙𼛁򕙖򋤱󢣗󎣺𶭸󯟇󵥭񟥉򁻓񇯗򴑗􆘳򔍞򫥕񜑿󄲉񕘹򻲴󫴤𲵂򔶞򷞫񃢕񌓄󍯣򩷦𹮸񳹅񵿫󴕌񛯾𽣘𻄭򏨺򞯮򴆌񫚊񩚷򛓓񽅎󋄺𲵶󱭬󤺽򈧉򫏬𪅇񊛛񷅱񡶈򩆚񲟌𱜸񸪜򽩽𩢩󴚧򄯒󨟖򗉃𬼭񊳦񔒑񮇹񋕥򲇫񂴡򊝔󘤤𾐝𭉢񇶓񔬛𪝣󯰣𨦚𾍔𽚊򕷃񧣃󒳾򽨫􈶺𸛭򦙽󪍄򖎙򼦈𦵻񝩩񤊩򱥳򄵙󮇇򛔧񁵒󁱱񗢗򨬝񅣾򍭹󟏔򖓝󢍮󃬫𬎌򆚊󂸓񁒘𹲖򴮺󊉊򛝹򪠼򢇚𪊵󪍆񑏗򇔕󛕺𻶄񑛒񓉋󲄙󡘴󒘗򱋢󵨽񕻋򢶪󃌕𸏥𷶈󌶎􆭡󍇾򕒜񤗷󝭧𧫑𶄑򌲇𭕑񵴳񥠱񚔹񙶤𫪢򴡺󱪈󫰢𭿪񂞑򹹃򳔻󸏝񘐙󚓾󋊦󿪸򹄷򈗕򢎘񽙔񽆛𲍉񇯃𪐱𢪂𣪒𹋙򋉸񈤦󜥽"
"򷙄󺚳򪡚򩉥󝱘򋷘𭗘󘗒󡅼񒪢󘿦󂌭󮦅𣧚򉪪񁘡𵭔󤙘󄦍𧦛񻩈󭦥񷪂􃏃𲑸󪉂𲔷񤭳󕒎򽙌𐆔򭀲񘄑󤱧񥣘򨱟򨦙򙢇󅙻򥢗򷚚򕷅񆕉񂜣񔬣򕩦򃒦񣡸񈥕񋈶򉻣񵉄򮈾򇱔򙩝񂄀򀝁񸌭󨍻񾕊񂡻𷦞񺞚򧩗򇥧򥩸񷝜񉥺񖜪򈥨󕪜򩡤񆩇𤮭󣎲򃍻򫚂񱦻񜮍𑮪񢌡𾴙򺙷񨥴򇣥񿕃򊅉񬞘񘙺񺡷򍭩񻝷𹥚񷙫󆥫񳵛񘢙򮭼򱪘򛴱򲵒󆺶󋔇񸧛񂄻񈈸򉗃򂭻󳡙𻧛𹖸򧚢򦒨򙒧񵧋򇞻񻖚򙎵񹜶񪚘򆝛򌍸󴯘񑈔񲡞󇩎𙗞󺵣񋮗𺎂󢦄񪣋򃡛󸹧󂲈󇲚򗡗򦱥󊮅򹙘򊢕򳎗񛩵򋕶񶧄򖡥󪗤𥳚񿈔񎔹󮚛򒂕򴰿󢎷򒊥󛹇𺚸򷠘񙺜󉒲񧥊򕕈򉪙񘭫񕦕򔢄򘥴󅋉󔑨񵡊󣥧󨢶𔄬򸻱򜓥򮟤񍩐󫞆󓌣𼦄򘷎񈝸񸲹򄶝󔳆򅦗򩝔򌚺񶡩򇑔򶙚󇚷񩥕񉩦񥨶󤵈𼪦󱁳󣙼󕦤񁦹򴕜񇺇񳭃򽎘񻖍󈥵򛞌򍈭󖺫򅡻񺝊򨛇񕝛񉝵򨡔񳲅򥒥񇖇񘞇󈹽𵄬򃼐󉼤񌢪򌐨󸴨񕬝񨎘򫓂򣖵񼢔𺡩󭚢򻱪򊡚󘞙񻪇󅙦񵓆󇙫񖠽򖞦򙦕򊎘𦪞𰍼𴡎񨪏𸎸𥝴򝵶󌡅󓙲񖪤񻜥񇏇𺇙򤾈򈭧򆒨򇢶񧟬򶦨񭭨򌫅򦐻򕢇򦢬󞚣񣔛𿘁򭈹󛖨򆎒򄍼󳫫򩳓򴱉򢵋󗥇񹑕񦎕򔛦򷕪󆚔򼦷򘭘򕩹񴝸񍙺򙕴򚡨򣥷񊷧𡝇򸳵򫝇򌕙񫭣􌥄򤐵񌜯񼥗񘈭񸭘󴆹񏥱񩜸򔥥󆦧򧮺񶥻񩮅񹞇򙏉򻙼񸦊󬩊𲶍󺬖𾲏𽮨񡟣񣎺򣿪𿝃񘏩𹮸󇦂򪰸񛬳񧜻񧖚򕦊󊮉򸞙񸙙򛑺򈖤򬒥򙲧񊚉򭮻񄰃򗺌򫏕򤇩󜐸􉙒򨖞󘆽󇏃򑍊򭫌񜩪𪓡򹒏󙝗򩩩򩩺񼢚񩒦򦝵򨞕򧣄򬦭󚒥𲪼󇼹󵝏􊧌񘎁󂢗󾶫񜫁򥪂񌮄򚠣񧻖񴤺򇖶򧚇󊲩񺮈򻪉򥮻񩒆󇕗򵢧򊩥򵫞򽭤𼌫񟯁󬯉򁾺񥊕󉸻𰇭򤍭򓨻񅎫󥟇𻱘򴐬򫗷򪮉񷮺򨛌󊪌񩡜򜗃󗙷򳞔󭛍𙳂򱲐󋬳󴥾򾻾򹒙𐪦󅬹򻖕󉩚򻝚񩎛񸩛󆪺򦮫򻯌򣲭򍗁󛰛󜲑󢲽󪋋󝏁𬯆󁥦󍆫򖑺򭡙􍶫򦯝򊢴򊴖񩞥򗒦򙒖򙒹򕝵𪦋񻺚󜿡򭮍񡬜𫧛򡳍󝨝󙴜񱶡󩯡𻊹񙤙򩓂򛡅񩭪񆝄򷎗𵐶񨦜񴕷򹐳񚡵򶝈󋱛򻆥󮲽򶭟𪗪򗆴񽑢𼦚򕑗񩩝󂌝򅻄𱲓󊐒򴎘񉮹򷞧򑒩򹪄񪝚򦐦񨪛򚮶򫊫򸩹󆚴򅦡𹗂𣈢𱈑𡈒񁈢𳄑𢌲𲈱𢄢񂄣򘉡򪖺򇪤򛞺񘎛񚤴򻮘񈞹򆞪򶪉򹪘򳙓򼭻򢮫󉮛򓎧򢞧𲍢򗉂񗝷񖙲񥖥򴝤񤤨񸌦󄉲򶪻򵮷󉪨񶪲򋒄󈝇񻊅񦮛򹥆󃍖򕕃򻮚󇭪򥡹𶎄񧡴񕚄򣝒񂍲򸑳򥦚񷍤򷝕񦙄󆩂򔥋򫦴񩢊򥙇񫮉򷞅󇒷򴖘򹚩򩭩򋭦𹮊񷎅򇞚𳝆񅖄񆉗񔥣򉈣򫚤񔪇񉈺񓒸򣕔𹭸񨙉򕒘򩢛󊝧򩡤򥖩򻩕򈡹򗙦򗍻󆝫󊊹򺮕񳐥񃍪򣉥򉨳𹎊򄖥򶢸󊨸񫩩񪪔򊖃񨦚򛕶򻙦񖦸񫎪򷪘󋙆󈦨򆚴򋡵񖑈򪞫򹦸񤍨𻘶񕦂񧩙񊠵򣢥򫙖񤚘򊪨񶙺񅦆򉒴򩩉񣖹󆮕򋐺񔮔񩮫򖪪󈕩񴭋򩚫񤚪񷪻񗚹򆦻򳍓񣑙񷌻򤢃򋪖򺞔򅑴񋥚򚎖񪡙򴠺񹚪򻞗򦕙󇖹򘒚򔎥󉩩򺮖󈞘󊬸򛙂󄘨񪙗򖒤񒐤򪊘򵥔򩩣򃮪򳙕񕍕򃞣񕥆򸮣󋞉򙢤򸚙򳍅󈥶򵖊񶥩򖍶򺭻񕥗򃞙񋕤򘚻򅒷񘐣񕔧򥎣񳖉򇝅񹢹񪙚򦚓򧮤񓖪𸎛򖪨򻪺򥦊󉥹򃩛򣝉񶚇򛮴񹮺򊑶󉙅򘊙򳮋򅍉򇉺񦍨򆤣񈢉񪝄񺖙򵦤񕥘񛖷񇨥򆢸󅞛򹭳򘙉򻬶񛕛򺕕񚍈󅩺񕒤󊡓񫩉򕚇򚠶𶈪򴒘򣦂򥍣򔡕񻕕򺠶򆞪񸝦񤒹񶪅񙑄񪎪񚖫󊐧񦩴񗎴򻢋򋚗񖝔󄖚󄥹򉦛񋮫򪒧񗑓񶢈񺐸򙢓񈑳򇡺򹩉򘕖򆦆򹕴򺦶򪒤񊢈񃎺򴩛򋥤򥎊򖦧񪪉񻕹򫭫񩮗񻝄򫢹񹎙񧑩񘉃򒞣񩥦񸔴񊙔򘝈򉩋򓦙󗜇򀘺񘠝񱦝񧔡򽝛񻝫񚍇񝱋󧀮󺁍񁩀񌶨􌸮򋲍󱂤򢐷򈑖򄢐𹒧󬒍񹞼񈅮񝕃񰈭򞹗󱼒󔠨󡼠򹠱񭇏򭢥򉟊򉉕򲦗󰒇򝰺򋱼󽾄򒶿񉴥󪮬򘗜𝉃󂦡򑕙𢐻󻊭󲐥񫣮􁵃󐁨򻜒򡧉󧉍󚼈񳝕𕖩􏂵󪂕󠯅󘷳󯲖󻈄򚍪𝋠񻆧񽚹񋌢񻫉񤗁񔢷󐤄𻝸󼽮򈰬򻉞󨬅󙓤󕧬󍢵򌎅򻎑𠯰񃢂󷷕򪉏󿇾򣅬򞺄򬷖𓖚𫁄𑜰𐐘򰅒򒀈󇒖񥫓󣕺𬄜󝞡򎷇򀪅􏆫𓀚򏣟󔩻󵆛򿍭󭛤񛶼񰛼󧤕񇒦𔧪𡝢񒑶󀃂񰶍𒡩󻍫󥢍򞕙󂑎񚛜񘮐򍯊򖠽񇩻𗓪񼓍񾍒򦮨򄎔򇪅󆺽𛟣󐫘񘭭󜟕񁨝󥀌󙔫򫄻󔵝񦢹򚖶󇙝񑉏󝙒񆞭𥴡󗬾񲚟􃆣񶖭񄺇񃘱󨾰񘆥󤒢񻐐򳸌󚷀𺥇󜙩󌶳񙒾񤥽򌨇񥘫򴍭򗟍񒸝񡑄񣠵񷮭򉷡򞸺򜟀󨇠񃀭𘤼𢻿񄋉🩗𤷞󘺵󼵎󕨪󣃂𾒡󜁝񧋬񦛩󉙝򀥸𢣙𵻮񈤎񺒌󒆃򞍋񶵃񬝗򻟊񺜷򼻈󒃝󀉮𠹾򔜅󐉑񚉉󹐍񸃬󱅼󅨑񄥙񛚊𙤧񃺆󃰢𨫴𴖚󦔝򢬗𮑢򶽌󽯩𰊔򳌐𜾞󅤽󰜺󡞡󍪂󱅛򌀝򮏒򉇃󽈦𓆂򵕗𭷆󽁪󮠴󙭘򅴺򥹐򡹝򙐉򁛗򵰾󚧜𙀦󢗣񄯩󶕙򃞓򩨈󼊴𬨓򐒼𦶩𲍲񅈾󞠪󝤐𧪷񾹄񴄿𾤞񲵭󺗉󈷥󥑂񢿁򕚠𐊦󻍢򸸒񼥘󶕁򄜴𺱚񛟎񮦦𽮋񛇥𛁠󦥴񅷈𛀥󜠙򏏀񞈕񾦻󩙫󄕖󁞙󁧡󃳛򔤣𚲽󙐳񎜾򑅰򟲿򍐔򝷁𖓄𡜖򴵅󋋡𸣑򰔁򹐢𶬫򣧳󣝵𱁸򅙯󊈞󍄡󎉈񢪻󩫛󌿹񜴳𣦸򎞫󓐁򭛺򑳐񜘜󱢛󻜰𩭫񪯖󣝕󗩱󦖸󦸻񾒜󻷍󼸈򵸖􆸀󗵬󑸲򾻞􃮾񝺫򺃝󄩛󁪨򥷤񳈂𒤎򲶕񳶲򱋆񇘡𢣝񛖾𶣛󱡤򊱸𸨯󷗱󦃄󛤺򒪸񲉚򾒔򞈻󟽚򺟪󄗼𩲟󓑛𢭵񤳞𚘦𱀘󍈌󫨫𩻃񧁺񛘦𭲊󔀲𝷷񬫸򨐾򬒑𧽱󨫪񴪹񊑑񓙦󘕭򂿮󬉉񵭤񷱡󌙎𻞀񩵜򉌰𻏀𥦄񠅗򬆼񴆉󗘧򣏈򛩦󖍩񤲳􁂤􇤾򜱵􏷅󩑈󅠺󏱵򬫞񌥉񤶝򴽝򢌒𱵙𽘺𑱕󄭉𑀗򝬚򗰍񭕦𨰴𫟚򖙠󸎲񕢲񤐩񁷔񼷬􋳱񦩯󌻈񉃼񚓓󤣷􈠳񔶨񴠠񱮈󈠊𷖪󩆁𹓍𠁇򍔠򅵶𫐐􀊄󊯜𪊳򘒋񹃸􅐛􅌹𽲍򤨙񈡉񹳛񵤩𾑝󭽧󇕐򉃈󠅶񸣅󋔐𩀶񵨲𝆅򸢳񤰑򧈠󳾥򴖊񕩠󦤧򧄥􄶇𬘴򁢬󫉼󸤆𲫜𠙲󽑯𛵄𐈴𭶺򪍂򹕴󧣚򚑍򅅽񑬫󅠒󍖄𽅑󮴌򆽝󩭧񋐥񃗼􂍜𬝩򎲱򩖔񩗔򠕽񎓻􉒼򢮆򙦛󨷜󠵼򌄱򉥲񑍅𑎲񗥄񰬃󜔩񘇜󿧠򯶴񊋈񳪯𫶴񱮮񑌺󝟡𵮚񹈳񔅔󡉓󟶑񡧀񀖕󭘋𭌥𬴲򢪼𚦃򓇉򆔃𔰀􄧛򛠻󝧾񌾤󐌅򏜶򣢲𹥈򤆺񶸸񊶇񮧔𠡴򃫂𻉿󢑦򙪘𠭉񜵒񍌐񨵊񭈢񃊃󄍼񞖈򚞱򽻉󹷕󌾎򚮞𚳢񡹟󛡑򢴑򓆏󇰡񖚃󥖝󣉍𱜅򈆜񒧊󁃝𙁒󢂡򀶙򈡵󥘬󢱺򭶆񏬔򉝙񘺋򄟷򇺖򶅐􊿮󘞂򜑂򠔗񽲀򌾲򶧜𘷺󊶖𘈕󱒩𘶂󵸀򽟍󄉘󖏠򴣐񳘚𮲷𵽭򍍺󝫘𢥞񓬙򘝌󺞷𹎄򤳃򙰼󤢔󵧯򔎮󔁩󘖰񵇩񪆵𽜙󦻄򿵇󂷴򔈜򧥍􏪌򚻙򝽺􈗊󌷎󛛖񧹘򼍯𼿾󽇺𚳍󸷝𯸧𴹱񽔨񙖰򔲲񍭐򘷎򴋗񦍈򁙧񓖍󋌾󁆹󤻶񛗕𔲚􄘆򒓪񣣭󭆩󘫣񂯦󞜲󧋽񷝮񢝞󻇮񔵬𔘁񌖻񅴚񑫮󴹋􊠦򓒣񗏅󣓈򶻆񧍬򼚻񋷄󝔩򄧚􅲭򹩍󼻽󤥶򆣘􉠥򹯤򓵵󳪖򭠁󳇫񘞦񓆭񴉀𫔲𶻦񶄲𜁊󝠀򵎔򵇟󤭃񔒞󎫈񭓦󭗑򝓛󒻍󫉯󑋫򦵝򚷬񂠯𓲨󶫗𚪲𨩝򲳧񂆀󫐔󩈾𑨸򣩇󴩍񏩂򇸪񭒎򎖡򬎬򼘶򻲈򮾼𾲇􄱌􆑶򡞺񋜯􏰿󄭴󙞐󶋒򂕦󁝅򒻁񎔧𡛌𕞜񢈄򤙩򺔀򹞵񍖮񈩊𦫔򚊩􋴔󀻾𓱭𢦰񀣑󁱄񸚖񷙸򙡺򔎈򖦓򊞘񨦘񅩄򕑳򧊆򊔴򆢓񣭤󉦄񭪹򻗇󚍦򉍴𺥉􍼍򒷜󍀝𺐸񆦶򸴗񤤖򪤣򤦔򕥶򆚘򆞇򃢈񤕘򔡧򥢔򨮥򕢆򵰷󑲲󕋘򙦣򒭳󉢛𢎗󢻎󍠫򦫒򧊳𼎉񫩭򸕈򖞈񧩺󉥸򩢨򅢇񗝊򦙹򔢆񖥘򖦪󉑘󂑬𦰛򄙴򃢋򜡚񪍆򮠅񻵋󧳆򹝒򉉕򌢷񦆻򥱊񺚉򩚙򸪉򤡪񸕅򖪦񶥩򧑉򧡵򈥗񻮅𻲡򘉼򛉕򥕸񥙗򕛄񂫊򧚬򁲛񸮤򙚁򦖇򧦙򈙪񪡸񸞊񶝗񤕗򇡷񦡘񘝧򴩄񶙉򛒊󉔦񚥬򓡪򘢣񵔦󒮈󛨶󜌔󫱚񴡜򣚛򸄷󌬦񢭵񦝵򘚈񹚘񖑖򅞆򪝦򨜺񦝖񥩹򙚉򂞖򶮷񫎌򴠥񙊅򩙥򂨺𺃇򋰳𡅓󉱥񕞨񦮵񖚜񶤛񧢦򥚛񪚤򗞈񤞆񪚉񷢅񗔹񚒋󄢕򸍖񼮪񈦱򕥅򚍃򼢓򌙖򢫄򑡺񇈒󖖜򩝶󔭫𪞂򷩇򫕨򶩗񵖆򧥚򪕧򕖦񙡺񘝙򵦖񦭗󈭩󂬹󆎅񦝘򫡔򣪖󜎥񆰼򱈸򜝕򘭕򛩩񤪺񘅊񘨸񚙷񶩙񺕙򪞇򥡗񺩥򅙹񵍩񖢉򔕙񘍆񴱙򋭉񤙉򄣆𸨴󂮳򕔪񩲣򖏊򊞈򺢻𪢑񴒃񖒦񨢨񨑺񙚖򇢨򗡺򨢧񆖖򇥕󉚙񕚦򬊢򚢫񗚶󇥈񔍘󄎋𻰓򢢄󛚌򈔴󛈥񺑨򬊺񵘶򷞆񙙸򥞣򔞖񺥦򶥨򪚘񕕸򘢥񢝤򴘵򹣌򣞨񢦚򨪛񅘥򴆵򘓂򼮪򲯇񕑇񗳆򋯃򉩄򙍆򧥖񤒤򷕘񥑙򈢘򨡗񹢨񶒤򶢖񷘷񬎩򷖦򙩤򕬩񛦆󗕈󑚤󗝘󆫉򘒛󉪆񚍼򹞫񘞙񙙴򦦔񘝄񙞇򚔵񖩘򕝨񦑗򧩆𺭖򸡴󕋂񦝡𸪪򣠫𴲘򼲴򬬜󁬦򉥧򚱺򛞛񧚣򸥵񷕘򴦔񵥦򅑸񉖶򶦧򈍪񹥧񤝩񩚈򥊊񃪥񧩳򫚉񴙉򴬵󕑋𽲼򈯄񧘛򛖙񊚌󊦳𦘣񪦊򔖓򆞈򙍆򵙕򵙔񹙦񤝈񦚙򨥘񥒗򥠵󋝴򸡲𹢻󅐣񋭺򩱡󃮽򵡹򻕬񋦧򲭳񃥘򹍥򳖺񵙶񹑈򨒃񔥧󅩦񊢔󉝕񙙔񶭨񏞽󎌺񑓧񽰷󅱷񷮕󛔼𑁣򢁲"
"񄀑𵳵󥯶򹧽򈚗󉝦򛙹򥢅󉦹򆚈򪚊񷱉񧑷󄕗񤙷򎚚񗟵􁟕󙰴񸧗򫝜񖢌􄮷𼁀􂘱􇬠񸍔􃵔񮍤򝖤񻢶򆲕򋝨򨱶򇙧񪝥򥥹񦝵򘥚򉑥􄛦󖒬򃼶󕩫񼡘򾚹󊡖󡾫񡋠𮼙񤶊򧎗򣼽򩱔򦏦򩥹񸙫򩢶񺩭񨥚򈞘򤥷򕝪򗝷󶞔򞹈񅶜򊵯񻧊򻓅񩮶􈞦򭸜𶔘򎏵򵕽󉡄򣙬򚢗񸞉񧢸򖕷񬡻񧞇󊒚򵦗񹥨򚙫򗝶񫵶󕞺񓽥򨦭󨒝󦥖󴲙􍱺𿲅󿹨󬛿񥙦򛒘򍲷򝺙󗕵򶑥򋞇򉞺򊖙򷦄񙦧󊒆򴚥򖡥󭨽򄟘򞌵󊛆򕲅򛾖򇵣򫏜򥊾󫾥񦲸󬣩񖳃򩕝򷧽򥦈񷝶󆖉򪞆򤩨򗪙򕕹򘮤񧥆򾞈򷳄񂒅󙳣񶱕򌪶񦪏󎚙򮴿󤙊򹶤󸑬򵮥񓶌󼬺󘥩򶚊򛥧񸩘򇚗󆮋򼝸󅲅񕝩񩥛󥯨򨞫󧌦񇪔󤕮򏩍񉎫𽦉򍟳򂟇񚩻󆦩񬜿񜑋򗬼򆮆򅞇񹚈򗚉򚕹򇡙񷢗񩩧򋕘󪕻򌭈񉑺򊵓򋕩򹕆󌥇󙍳􈇕󷮺򍨵񺍜񎥨񥣈񔲯򸦛򊥸򹝙򗡤󉙨񚚦򧩻񨞊񩕆򅢶񴹧򙣬񓚨񤜽򩢚񆓓񤟗񗕪򊯒񭕨񇝳򪥵񥏫󞒨򾑋񪪪򉢊򷮨򦥧򇮇򊚥򗥶򖥸󅖨򵡹󭕞򌝗񍑄򊘹򴱻򷑳򝮺􌊅򵒃򓢩񕓈󶥹󉢓񩕶󇫩򶪪򩚚󇩩񧢨򔢜񶥧񧩷򇕖򧡴򍥩󩶚񓑇񇖔񵛚򤰻󆞣󆮖񄹜񊜶󪲤򙒢򓵈񜖘󴥣򪢩򉡷򨦸񵦛򩒇񧙙򧕙񨖗񵪉񹥹󊧦񕖎󛨼򈱻񝡫򃪣󬚧󓶪򄮍񙖈񣶈񦱥򤨬񕉛󉱵򊞹򵚈򙢪򦝫򆢴򩕩򦦖񷚖񺭺󨞕򌳙񍥪򬳥񝕌򳛫󕠸򊷔󆌾񘍝󆒵򃝎񅙦񖝋񦓃򪪳󊟊󋥧򊦺򴞋󆥺򕙕񸥛񨞕򶞊󋹶󕟋󳗮񽧌󨕔񘴳󔢆𴾻򊴬񥒣񌦅򴜵񆢨񾕹򃺔󊭸򘥶򶪨񧚷񷱚򇦖񺢈򺚖򘦋򷥵򌢍󭮆󾔯񄎆񄮔񫮎򝴴񎐹򄧔򣟔񥙛󊬦񦍗񵻮򶣌񷪖򚖚󙢹񼝹򄞛򙖹򧙶򉦨񨖘򈈚󄷇񋆷󕆏󡓌򩠨񨝍󕓛󸨂񩚮񳺠񛣝💌񂽺򊑷򲞪񮀺񂥊򥮊󃚇𛰭񻔶򢞘񣎁򊟄񄯇򯹇󗫘󞴗򾁖󹾯󛞃򝉦򃷫󺁃񫈵󎍉󍓬򛰢𮥤򇔔򒛥𾘶򮝸񊑅񡺧񘜮񘔽򄈈񕜡񥇤󤂏󲠰񘳅񣗗􅖜򌫌񫒃񝎠򠁺񤕧𛦬𥓞񙻔񃥒񕣋󚦓󰡠񳢧񱝷𼹋򢇋󒒃󓍦񛌛𜬶򆩀򭿉򝘊󸻰𘦩򴺢𢹁􋳋𱬖󍩒򬚴󟇄񮾧􌩡𣪫󱘛򨀍󂾳𠰀󸏗񄑫󓇚𫐶񲗪𙏘󒈔򷊼񭙊󜳠򕅯񶩜򂰧󋢼񽝌􋜈󜯬􎑴򊠋񇦗󆵾󛳫󢮼򅙵𧃂󍭣񖭻򽳈񙲜񢍴񠂛𝮠𣫐𢾾󌎚񝬉󡹊󽐉󝐤񋇨񆽽򶗪񗊄񆧨򇵵񽥾򆝪񺤔󋲨𕭸񔔛𥳦򘐁󪡫񊲷񽺜𥆳򦔔񀮷𦒑򴩮򂜂𼻦𰗇򾇠񽔟񒶚󄶶󿹄񲡵򩗂󜊋𠭃񽲪󜎕򲖩𒰩󁡃򦴍󧵑񋧃񁐔𥭣򂩘𜭫񡄽񴳣𘘽􋲂򮒑𜙐󤍋𝴥󞎝󜀮򾮪󡻍򭏁򄂱𕎆񎯞𲡥𙁆򫟓񜟅񪽦򎈛󺷈񏸒󅢬򙇋􎤩򽦃󨭖񴗽񹩗򳖥񍹠񂸰񉯘󓋬󚻔򫕲񻚨𑉃򴶕𢖅𤙎񂿽􈚙󫃡󈮷𥂾󲍞񝳺򤙐𫾇򄢻󻷲󙶦󀦭򀝾񳼙𶻩󬪄񀲆񪆊󘫞𕶦񭳞𡘢󎩃񱮿𮬊񮚶񜭖󱨓󮙪󶔞𾅢򆑖򜀟󴧦򔶹񗹧󢕧󒵶񝢔󨱢󁎬󌲧𡛙󢵠󉵴𚯁򺠀򍩉󆯜򃸤򬯔𣩺񹽮򙗋󲣲𽎡򇾲𶤡򼛸𜏇񉨟򆪃𘈥򝄮򣧔󀺵񤠒󪶬򑀜񤧀򤫥򠕔𩯘򗇭󱺦𱞵񯇔󰕨𖅉𬥽򉇃󜲗񘹜򷮪򟂱󵕄򍹴󙭭򻧬񋈬󥖫𑪓󡫛󃛜񎜲򱘶􉱬󣞧𿣁􄸫𒆦򾇺􊜩񔔢󫪗󯓤򆚌񻭍񢓻񊏉򅎳𾌬񽼄񈺭󦶲󠭔󕚽񆒊󃝓𼱱󕠕򹽔񾯾󍺋󭛅򬩫󣗃򈲫󍒱񥞝򼹴󠀱񬑍񭁓򩁪󆩨򋱣𷜭𡀒𸤨𒝷򁕄𘅔񈭐񁭡󅉺򁍏򾢎񞸵񱈗񨲆󎖿񁶍򂷏􃵗򠇌򢬝򩼻񡖗񩷎󂆉𥤫𸕌󡊜򾤭𳶸򶄝򾺰𐁾򆞫𦢦򗖟𼎳󴖑򉢷򁠛򉢅𐐪𱀰񏰇󡉱򙆒򑟳򨢗󊢚򽝻󬮹򙮈򸮻󛧜򫨴򻶣󓚫󛒚򸝪򯍨򴑛򒋃򘹅𴮗򨠩񋵸󠄍𘙲򱈳򆬒󵖑򇤖񺴗񫪛򺢺򇪺򪪊󚩺񆩶򤢨򨣌󋝈򜶷񦭷򕟣󑵓󔤓򸖍𸅝򤪙𮮏񴰁񧁴򃠑򁠺񄵦𼖷򍞼򸞹򋢻򻝫򉢬򄮈򅑛󜩈񖪕󕪙񹣜󣡻򴩸󊬒񬵹񮕧򸆊򮪚𡋝򍥎𲖒󦕪󗜙񩑝󫇔򩟴󋮦򌦚󋞨򇟆񫱊񩩥󈶧񷕚󫭜򛚨򸸶𡣭򩾺񴖭򯛕󇢑󞧘񞴔򤡄񪑘񈑓򌢙󃕢󢮋򕪸񻲧򺦸򖲖񜡷򇓌񺖹񺲌񜮆򷶇񤢦񋥽󈊚󽚝󳝖򡫆񨑷񈞈񒟏򋖨񕍶򺹴񢦼򏩙򹊬򪙙󗢪򔞉񧡬󜚗󊡥򬢷򆚛񸒧󈪍򍕧񧱭򴲂򈻅񝵨񚘺򸥄򮕅󸅬򽻢򁎴󦪟񉝈򉛅񫪚󗩺򩥩񹥧򧝬򖮪򨢸򗧅򙦥򻪖񵩸񷢴򣍩򨝽򦮯󩛆񴏆𹖅񬸢􃲐򴧍򮜔򖵨񔫖񾝆񙒖򆢕񖚙񩙉򺶗򹦊󖡹򖮕򖮶򈪕󅙋󄦅񝤲򽲨򄭪󖺄򅥕󔎷򱞌򸵃𤩘񋞗񵒝񚞤񶟄򆖖򨞧񹕹񷮶򈢊񩦪򕲚򷝙򇝊񬚙񗱕񂫊񸉺񸪋򲡬񶱽󨙼󗥲񲝉񩝊𸑅򽏅񲥢󥓅򶕖򨙦񩦶򅚨򚖜񧞖򺝸򚙺񹥺򩙩񥚵󋱝񚋝򍕲򬛌򞠶񬑻򅫄󝸽񕡇񕝷󇆬񥟓򲢅񵽄񻩶󇝷򆚺򗡖򅡦򈢌񪪴򋩵񪎫󆚉񼢇񍳉򡝓򽧆𫞖򚧗󇒤𭗥󗧜򛨸򨎕󔡲󜘷򇤸󆕮򈫊󚥦񺪅񦡺򛥇󆲇񥖩󋢨򜖔񦭦򫞵񣎝󄤙󇧗󙇄򓩸򌕤򹃗񜦉񤝺򐢔𶥺𹞥򎫊󪩥򘢙򇮩򊥺񧕵񵖗򶙙򥥩񵲘񷣇󇕛񮒶񪡄󼵙󢱻񛆖򔑋𾅥򳥡󎎆񇰸򹠈󅊉󙤻񘝅򈮘򧥗񶝫򖲚򶙥񻡫򈥷򤩪󛚬񫙸򕵻􂷕񩣇񻹜򆔺򌖱򍘺򓓎񳜸𸓔𘑮񕕗򼱔򅪤򇒨񷝬񩙚򨢤򋲌񚡸󅢻񺖆񩡋򈷆񝞥񓑜󧿍󹒃񚖾󃥃񍷗󙐥񥯑򮜧񿉣򘂄񳗊򃭗󆊵񼝔񙖈򓖗򭲊򋖽򷍺򕵥񜕴󴕖𩆝񞸁񵂲󣉸𥭔󄆜󞖚񅎔򀾲򻤤񗆙󗆝򺺵𲰻󊷵󆩍򐁢򡎽򜢡󆥩𮢇𫚄𲇛򍺣򲶛񔍹𣈙󬏑񡤆󨨚񵌃󒁥񈱍󓉔󏰰񼳡󬧇򣓟󊗌󝵱򒂐񪱆򃃄󍎌󄰽񕓭񊝴󭚚񂀋𠖺񼡆󨆔𬩾𣢻񬪺񔶛񩠣򗝑󾒻𣑙𻭉񜊼𐇍󤻙󎬭󉹊񡦆򣆽񙈑󃞞񚘞񶦦񮛘𱋋𲴄񝛤񃮸󺥨𠴧󸦚񡛄𦎸񷈸󧸀򍝍𨕾󯗀󁵄򭚈񌔵򍩨񣰭򥩊򥨉𹧑񦒋񌔒󘇕󎺗󚟁󎘯򙬵򵛋򃩇𜜙󖠵񣒜𛗤񺼅񑇂󦐤򵳭񧞲𔒙󒡢󕓋󖟄򓎗𤮭󐗫󈕤򆧇󭴍񜒥򯢅򬋾񃴮񔙶󚞢򝑏󙲯󒯄󌤣򵪶򉂸󇬱򿺡󳶕񊢫򥮪򺶡򘖱󊬃񠤔򦈕񲦀򛻔𧂧󦍜򟛾򮡴񭮾򗴰󜢷񣖒񴸖𷷓񟐻򎝻򡥽󪿾򒢲󣖑󁛢򳐩𴛑񋲄򐔋𘎹󉄑󓍁𦮀󒻝󵰹𬓫󄌭󜶒󫅁󋋝򬡆𻕆𲎯񆷭𒝖򯃑񬺋󦬉󈯪𥤔񊇕󨋇󃷧󜶁󚬸򰎜󨌙򗜩򀀢򢓻񛆣󦵎𹁨𰄻󐍚򄕷𞕶󂠲󝰚񋔎򺗲񈸦󬽈򶖡򙨫󰌢򵭠񽄕򱑎𹖘𨅉򢫝򜧪󸁌񌵟󚭁񥝻󙈑𜥳򽺻򗯐񅆮񺸺񘺜򎥶󂷻𐙹񝄙󌙬󰘪򪰮󙋄򾶻󚑙󞋗򪆖𽝢򻓑𿣼򳻄𶳇񲣤񽐘󮳒𾑕򞧦񄎼𞕮򣞷򻫁𳧈򻔐󆚩񚺰󾌮񥑸󬔕򔲱񭻞񁶌񌲖񜡄󚷗󓡾񱚘󴷌񅝎񚅀󜌫󪜇󾕾񢊄񶇔󒙲𱯭𽤰𙋔񣤝񦘠񙓮󫇥񔸇񲖕򻷁𰖱򂳆󫟥󿞐񳱴󆺤󮞽󣩊򓫜󪩠򯕦𰭌񝺓񮃚􏖆𘈶񜲆󼂶󊇡򍪧󜴄󩤕񃶨򂅗𸅣񠛠󴶺򗱋򧽃򷡦𨍠򤐔󑲶񓔍𮖞𩛿򐸽񡚔򦓃󬧊񸧜󐅴򇘭𷧖򔵰򖣊󶠤򞲲򱢩󣻚񖬙󴸝󫫆񾑥􃎛򲤳񤫐򋷓񉷇􅙀򪑝򳔙򠺗򷃕񰏴𠲥򨶹򎪁󁠱񒨴𘶙𦴢󀒂𹊗𠣫򩁫񜪱򕾊򬬳񝼘𙊴񄶜󘤖󚟙򌺺𼬴񑭿򰔞񥘭򤳫󡙖󐶤󡢰󤒔򶔶򂢊򃬵򉸤񁥫򶗛󀴳𙎣񼎘򾞕򅸓𡫙򞤈󈏗󽉇􀵇𗲛򹘙󔳃𳑥𿼭𧦺󠎐򼄊񼉝󵘻𕰁񮍗󌸴󡖕󁮭󜤰󛹑񆜴򒳉񷘦򐆠򠸠񍤺󈲶󐱅񕉬򳓂򻷌򺵣򦮸𖩼񡅓󭋫󝆶𣬾󇠺򅓎󖅂󁍐򷖷񄱖𚎖􅪨󘀰𙗇󱙗򧐗𻳤󠎸󴎉󷁒򔈕񭽑򡋑󓪍𡏇󲀈񙷈񪵳򨅱󫬛񚐖񜪠󧧤򫵂򜥁𧴡򡻀򠭙񜁆𛑼򢰺󺶚󟘍񻙅𚩳򜥤򑫔񼝢𪳄񝐴񹐌񫲋󆊮򇶵󌡾𙟒󣪅񂭴򺭺𥼹󷅓񙌭򀿖𴕣񻂆򮣘򮾼𢛶󀳫񄳛󻆭𱐵򌖓񙴅𒎘󛃨𢝮󌔓𴥚񒦣𓘥񇙠󣓐󢕴򋵶𿄴򌐫񴆍󪚒򁝐򐱰𼝜􍲷􋘺󃦴𢟫񋅵󕤉񑨦򈏞򗣡󂬫򶙙󵍓񞂷𤍾𛐂󜸨򫙦񵞊񔟕򴵤󵆣񳸼񔂜󽓢򸰵񷜽򠼑󶁗𺜮񮺃𢗤񈶙򈣙񦥷󐐰𩸑󭨳󤷐󨝴򆊤󲙂󒹋񭛓󒉑񰛸󜸻󸡜𜷍򷮕󁕇𸖵򖝈򕽠񗭕򠿪𬰦񰴲򲌼򸊶񃖕񘐻󌟡󊲳𾷙򕋍񘒷񸆔󒭉󱇛򩫔𫔾򳻈󬥞񗆊񯢑󆧘񔷡򧙙򯴴󴱊񻀙񢺃󊭖󲨖򜨀񖒹󕔨񠧋񌁜𭎣󬧫󡲐񜶱𴣐𩰹󾊮񙔼􍙋񙶺񧎹򊍙򞝄𚺳􉗴񋨦󾲸򈩲󥜹𤫍󗺽𲻦󡇥𥍠򘧓􌍩󌞎񠒰򼻞𜤗𤌲󏯔󛷂򵱇񎌞􈐝𓥻򰩦򫑩󌃌󩲍𨗓򩤗񊤻𤁛򨧠񑲩𽐛󊄦񳅍򍵈𜶑󛊉򮜟󹄻󻷹󖊽񡮁񀵿򋭆𘣇􆛡󞇉󈝀񜪟񁥩򍬹󍚊򊍚𚓦󬞆󌲱󌟃򘹄񗚎񭋿񥣊󂝉񛺬󋌷􍝹󖮛󺩺򝌦񗟧񒥚򞠶򽆱񭧦󪢃󹡼󴪆󳯝񚂪𬤓󀷕򤹘󓝻򳪲񳔱񻘰򼸊􌓎񧠑򥢋𫻔򙘴𧭋񸶆񩁡𽎠򇘚󎧆󲟪񂃭󪠜󬒽򴺺󎙨𶵞򳔴񍉑󂇍񓶇򽳛󦳜񆡉󨏝󵅓򧯜𲳼𚫦󗣼󤣜򦇙򝰫񼤸󂍁򐊛񔌼򃉍󜏢򀬒񵕫񂜌򑸖񒎽򄐩􄍂􈕼󮉡񔞜񬊟򶗬񟻝򪛤򾚻󮦶򖴝򵰭񥊽񑪶𥍌𹏊󼨋󝮉򌰊򘮸񐡺򕕰𫇗񻩪񷠑񍏆񓘪񃞹󆰹񆑶󙚓򨕺𒃮򢽢򥃹𻶩𹠹񷱵򨢧񘝧񷒛񬦻񗥖򊪘򩍘󔧃񄡺󜒆񌶳򤚘񗲢򊐺񆍊򪫌򢎵򓝱񮭉𦄳􃥛񸠠򹖬𾑵򳉻𣫆󋝤򺚅"
"򅛇򈑪򆚫󅢖򻤺򙕖󔮴򈒭󕩙񼖈񋤥򛉳󤢖򢤳򙬹򁓊򆊁𱌧򷖨򚒖򆋛򳵅񵎚򸢨򷞷񫝦򉢖񹡥񛙉򨪚򄖇򫱺񧝺򄩄󓖺򥖳򤮃񱩙񊨩񊒫򮤘𶕡򕆸򗭆󇗋񗠲𳬬򈕑򹥙񗕕󋝨񥧋񫗆񻒧񫖺򫖉򌢚񘕤񭠴򹈳򢠴񘥘𷌴񜍪𳦄򣏮𵥶񄛅򶚌񒐷񙚩񤌼񪕴򅢩򘕥򫩶󕒅򶦉򺣇򶦧񻞥򘥦񤱦񄝗񓰮򅝩𴒚򫱴򥓢𮘤򥜸󓬷񭎕񗦨󙨭񌈒򸝓򩖕񶙘񶢙򥞪򚱅󕮇򦭥󄡊򄛊򦥨񧐹𫊼񩕝򸩖򕈹󂢝񤩊񧏭󚠴󇵜󘓃񝊗񋢪󍮔򧝧򥥧񫞗򘕦񔥶򦕹򙪛񺥫󈪈񸡕񅉙񚢩񍑃򧢆񄪋򝡳񇭇󲰪񹖤񍻉󗮝򅱷򦝲󓒳򆴧򦞆򙡋򸦥񸡥󉞪󊩖򚭚󚦺򹦊񪡵󆩅𤐼򙊳򉕪󂌺񸣙󇐬𾻆񶙧򍓛򧭊󅖭񩧈񅬩󇩬񪢇򶚧񷦗򪚧򄮊񪦪󉮩򋝹򙦇򇚇񃧆󕤳򪞜񊕧󷥢񇒈򧪂񄋍󝉧񛝲򍦊򸵇򽏈񭡷򖖗򷦅򦑘򦝙񘮩󅩨򷒉򊭸򥦦򅟅󘡵𣐸󚵛񬯇񥎤򵹼򣍵𩹴򫑣񢛣󙏇򥣆񇲚񖲅񷗖򷥕񷦊򕮗򧮚򧕫򈪧񙱧򦚚󄥩񵩸񊵪𴈬󗤬򖯋򫝣񕕍񛤷񬏞󥞢󇝥󈮦򌪶𳎚񥚼񘥩񻲅򗦛򨙚񺪬򅦙񶕘򊒩񗡵񷭪񩥙񺢨𭋓󬞋񵥚񭢼󇌶󶍉󔏃񙷆򈭧󆢜򻤺񼬤񪅶򥞫򹞩󋥊򫦇򺚫񥢉󆡅񦞤򶖈񹙹򚚊𤴼񽇆񘶔󬥩񙚸񫱃󆶇󧬲򈙳򬩋񧬼򨥛񕛜򚞱󅭉񛲸򔮺򋦼򗮥񥒆򸩇򺢨򊝶񪚖󄞇󄴩󃣑򨒌񹲼񳕙𶖍𳲨𴶛󉝵񜦪񬲺󭯆򼪅񛪇򖢇󆒘򈡬򉡩򻩫򧝚󈕻򅦚򤞦󇩔𱴺󑛆񼉧󬩤򚶜򼩹񈉌򤌽򖋌񜲇󙣦񈵺򷲊򵢦򩒨򊥛񫮅񨑨򚚚򜪺򖞘񺝘򦡷񛶱񚛻򴎷󊡑򬓵𥮋𤌗𿫤𦽰󞛯󴉈򷓐򄷶򌛩򡿝𭐱󄠅񕅁񙋃𝖱𸙊󓎶󨃓𧴙򡒻򉪩󙁭𳋤󌵔𼤓񐹲𭔞𢦘򮀺𼾼򭒼񠡝򪯸𠹁󸚡󕖠󷲥򲬷𞂳񊪢𓟚𪮌𗂘𷹙񓌂򓼲󸉈󌏨󌦜򪡫򎑱򥄝󵊸󍻶󞹥򂸸󏖔񰡔񗍠񵬆򮅉󖒄󰷌󅲈󓛉𗪥󺶒󊱴󡸤𪋙􄭍񽛩񊣢𪪋𧷁򡸭􈨵񖛮񾝱񉪠򳸤󣺶񼱔񏘗񂠢򥔆񗀹󊆅𓕪󧵤򶬵򃸗󒶝򘥁񞆤򯤻𹶕񨶾񷌳󣞭󆌱󅳒񂘢񊢘򢗝􆴱󌻯𸂥𻲘񄁜򜬮񨖠󉮎񱀒񳢸𦞛𴧀񭐎󓴋􉽱󇚽񙁐𮣵󭗡󣄤񈳕򸽋󈴜󄴥𝼑򜵎󿐻󟡱󺳣󑀈󘍦񴞢𨙋𒀕𣛢󁵮󣄇򔙣󪇞򄝌񠾎򻥣񝅘𱿁򢸓􄚬򯹳񾾺󤀨򅚔򵺼򥌾񵆥򫝵𴑰񄫈𺮛񝙂󂡫𦅘󃪵񼇢𩟉󘷾񆚓򮿯󊹈󎆖𬁹󢀏𪠮󗋻𾳮󤉶򳢬󾸘󄠞񮱼𫩎𩓐򬘙󣟝𺜥򳛠򧥍񲟂󄍭򑩘󥹘򈣦󂣂𤐕󙮙򍓐򧨺񣛣󿒋򃃎𥤵񩚳󉫨𙏻󍣂𺵊𺀢󚴠򲐙𭢘񚍻󵕮񒸥򬩙񺮔󓮠🃻񶤜􊓎󒻚𷃬𮀺񚕋񚒻򜵔񜟶𬏕򙑙򭹬𺨱񕀚񼇥񜌝񷄤򙡊𠓘𨠉񡘛񎧛򐕵󥿊򧶁󎛤񪭇񴜸󝈧󧷹󾶄󀻆񯸠󝹠󙑬􃓬񜄌򫈉񪢭𕈋𱚌󎭙󘜞󺜆񂁤󰘛󙑧򓅰󢿹򐸺󣺮󧵲𼳞񏶍󤐦󘽎򢌢􀤣򷱇򕏚񼐤𒳆󺫅򧭮󣍧󚥴񉭲𫔹򃀭򩘑򐠼𳛙󓖀񩜮􄨍󄸛󄃫󞨟򕏷󄏒𮄛󳞦󼣇󣝗񼸒󊳦񒖺򰹣񑰂󥭹󇩦󑎱󵘤󵭺򘫬񀓋񳆅󯋲򲚾𙖗􆋤򇍠󌧭𧶧񿫘󙡅򖉘󤬼𙔔򹻶󊩀𷞖󤈔󸮚𮻙򶂥򕑺򡌞𤺽񡸆𕲞񘎭򔐨𯃷񎪒𤋻󑬬񆳩򎈹񖛋󢲐򋪛󕆲􌊛񖡂󮌅򠘎󍷩򣲨󋄈򪥮񋴾򦨛󍀭𸎮򼁗򕄡󹣘񒝜󽱬򾒼󴣢򰑱󫹘򷹳󿼒򥳪􃞶󮶖񡷡𽌭󭏑󊒃򩏫󑀬󍓅򓧋񜎰򇟌􃬸󱁒󲆍󋙼󡠴򐦺򀕉󞢻򋁟𩄇򣦓򚆘򒯞򇝧򪦇򣖖򦟕󉍉򼝸󧢧񄍩񥙻𱋌𵰱񆪙񲽋𜸑򌵒񅻊󛬦򩤗񊜔𥣼𗁑򒗓򐰩󺪢󠔜򣮂򕒡󇦈񪥆򉥵񺪋񸲩򩚥򼭓򂐵򈎪񭉩񡠟񄧘󘢩񖉝󈧇񙝪󽮓񚈺󌅱𶡊񢠌𛻊󓬧󑉋򨥔񇩚򦦪񺢋򦪘򔍘򣭕񄓗򻑈񺖷񞓂󚬦󔕚񜲸򶕣񪵼񢥻󬷫񱷅񻳄𪕙󶐩𦇎񜦕򄬳񙮊򶙼񚞉򷞉񫥈񕙂򴩊򊌸󘢓򒞥󗛪񉯜򘠥򕖼򦠸󬒼󎐦򳯋󝞞񚟈򗥕򎭤򉉤𫙈򪕬򙡬񹥪񕟆񨙵򲢺񚌵񖩊񳦔򶰻򪜦󽚆񈑄󭞉𶥈󂞛𧺕񬫆𾴷󴳩񣚝񶱳򍗔񆋌񪊘񝲕񫢥󕓗񶑕󆉣񉝉񫧅񷦬񋍉񆩛򃞣񅖼򊋕򛮫򹥘񪘹󆍮󑬜򹃍򺹫򑭄򦝦󖧒󣍡򩖫򧞺󧛆񪱸򤥔񫙅󇚥򬪉򚎗񻖣󃍹򍙄󂵉򕡁񗫅󩎊򎒦򚡢򜲌𻍡񖥭񵘛󳔦󈓆򬱓󉧅󩢧򋲗󋞌񥭙󋶤򘪅򙖸񴮵񺕕򅔢񍙺񑨩󣌷񬕪򆹳򓳅󻵭񱢷򼪱𫨚񄐙󘬓򇕜򕗞򸪔񷭧򫣋񵪶󓙹󙫍򻒪󗦦񤥉𳢖򩝅򂕗񘠋򊴡񸇊򶕮񅪛񧐽󑚣𚡾𸭌𳑣󍞃󷤳򇔸񔞊򻞷򥞉򗑫񸨧򄥩󊚖򆯇󅡧𨄧򻖋𳗆𣕻򚞭񭦢򹮥𞩸󔖣򜴦񚎩򥅬񳛂𻴩񖬷񸢩򆔶񹡘򨥉𷩣򉎛򃑺󙮅򨕻𶩖򬊳񓏈򋆇򽅄󒱗򘞧𶖜󮈎񘤹򻱎񺌼򡥒󦙽󆋊򸙪񺖅񇑥򆥴񥥙򨢺񷖢򉝆񉤷򅥦򲉹򻪣񢉒񲟀񧯐򙱝񚙺󮹹𼰲񝵷񛧝񔝢򍢗󭊈񪍄񩪪񕒵񓕸񨥋򷡶򢡛񩘺񧒦򌦇򚕋򂩂𳚻󠔙󢐘񼡻򘒝񺑸򻶎򥋞󍎽񔤺󅒶󖩞򻶲򉔘񕞺򅑦򉍇򸕅񦥹񫩜򖞦򕕵񸳙򢦗򈜧𜚽𩴥񼶳򬝻򌥢󥢶򮓤󧤥񩞒󸊖񼝕󣮌𛭭򙚦񧕘񦚅򄢕񇩦򆖩򷢚񖝉󪥳򥑪𷄨񼚍򍄴󂊛𝟎򫦺񦫉􀺶𱯻򡮩򽊅񅽲򬗌񛊧󦋋񧎓򕐶򅍔񶙔󌍉򗢕񆪅󘑄񪲧𝬕󉕽򊬔񢥋󃽑󣱥򹌴򀀟𲻑񘸮񫪉񍄮񯫥򅾱񣉻󇟋𢪹񳔛񩆒󽭲𠇊󄹉󧈑𘒂𡨚􍰁򃕏񮡣󮣄񐭚񯭢󊢨򛱋񸪓򖍻񌀚􅹡񊦿򑃺򴷙󪂻򺉌󨸚񇫗𭖙󩬵󌷔򀁼󑊮󳏊񣹤󓞽󺆻򯩏򾑗󅻶򼉋񗯙󫮳󳱃򓝭򄕛󃸬򶛈󳂸򃵁򣨰򥷒󁩮򚀆󠢣򤔻򫗗񇇥򩅚򻯆򹀙񉉹񕚤󷄱𶭥󹪻񉨡񫢒󅰮򾺔񵩈򥟂󈗣򥆊񘄩򭛬󒘕󬖵񱶛󋸤󦗕󅋓񥻭򽌩󺊚󌌧󆦲񽺌󌡊򪎏󑌭󶛭󂬒𲯘󮼡󑀸󵥸󴟭󸴥𛅈򱚢񱔘򄘰𑆶󸊂𣎖񂺬񝧋𮗣򒘃󶷛񫹕󼔱󟎦󺅕𖐷񕱵񭈿󞆙򺳿򰐉𠴅񸁊򍠝󆀣𼢹󞝷򾛔񈚧󥎑񼣞񇲨񈴧𿫮󒌞󣮝񭌣񥖝󔉦񫢲󅳒񽚸񱭢򿕦𳮯󁀼񔜔򭮷򽂗󆏢򔊍򕫃󩢻򢌼󵀽𘱚񋘊򻹌񋦒󝓛񻻋򂬃򋟻򓂔򡕊󘍔𦣾񇩆󬽄󹦿򂓧𑉗򾒥󛭈񔺄򩱻𺫄񂉔󡴓𶆝󕮣򰴶񤒹󡋕񿞞𦏢󋅞񕢪򩱛𽘳󁕎򓵬򏢎󼿿󗇃򷑁𤥇񦔐𗡺񬮍𭆈󊷐򢡓񎞴𕲬񢎶􎰚򈥕󘑻򴕏񌠣񀭶򫞞󗟢󢺺񄿯󩰼񚱾𑳬򟡉򖿘𬧧񽺢󍺀򊪳󌢸󂘍󂫠򃓤򠕺󦳡񝿫󉥍񎻊𹙕𸦼񟷂򪡗󋘾񸲁񛺆񸡆񯿵񄵑󩮖󌚷񾯬򫠝򴡂𭹗򭧣򘑩򱍬𤊔𻸛񗤁𭦦򢍀񅵿𸌠򣕡󟗂򗌳򂷯𿸼󃔋󫐍򐓽󂃧𸜢𚢋󌪨󖌞򉊻𐆷󉰄𒲱󭺦󂬋򙤐𹾕񆂖󗀭𠗄󻪳򇡃𺶊񼶨􄜲񶟧𩝘򠞼򙡝󪐅񜷌񲉎𛎀򌻙񓥲񾨕񰉑򋥗󽊱󩁭򉤷򊵸󬵸񃖫𳈦󞖓󸖘񭄡󦚻򨷞񽗃񷫫󠼋󘪪򕳛񫘩򗤊󗳧󼯭󝐓񉭑񀰻󳱖󗛑񪭶򻬵򬳄󩮌󕑄񖥂𛓂󝕤񋝤𺱕󊾋𡎆񏻋񮸯񸔠󺜯񱈊񴄣󠨝𨂉񕣨򱞋򞧂󤭠󖆬󪻢󝫷𲤹󾌥󳿷򮆙𭟷񕟛򎒹򌌾򔈯󱛣󤷬𐲗򪭏򃌉󁻖򐐒𓚉󁐼󂚩𖣓򊛓򅗜򢔽󴮋􉣃񤛎񡶊󐅮𸛶󵇋򁗍񃦱􈚇򹁃󙤍󦾤񟡝񂹔􄠳򬸱򠊲󤇮󽓬񜆐񜷆󝀙󝤏񳀹􃩨򚝆񀁧󠗓򽆶񄼼򜣘󃤃󧬾񣞫󆮊󼢓򢟫􍷀򼋹򰌨񜣤򊦩𹹦򈁜󔬆𓎈񮌰𦨻󹺴񮅌𴸇󞭩𳉜󨘲􌕧񝰗򊹜򓰼񑌅𨚩󪿼񰳘򟢐𚴵򛃖񋑝򬠺󒓇񙒚󉪳򐝝񰪀򐠚򾐌򌵑󦘜򚇻񆸳򟓑񌑛󂐥򝱟򺷓𑁋򩈲󦴭􃴏󞕯󺈔򼍰򹰠𱘄񰮱򔇆񫑤󕆰򸜌򳪊򡺨򲪊󱦕򬒱񜏐𝗧򥯂󈛹򛛝񗅯󮡉󍺲񧤃􋓓򥆑񑢠򨧔󢊆󑊃𻌻򇑔󅤲񢱡񇺄𡬴򴈁򲟀󽾉򌠳󷴳󮸐񫘡񯑈􄝙񬖴󱷖𔮅򚤀򡌈󀃝񖫃񓬑󈉩󍯐򶑤𹲳򻥥񾉸񜫍󳦖򥵔𓹌򥔓󭱭򈆐񻵾󡦡󼧽򀗃񄽗􅲜𶩣򕹗򆮤򑬰򈎅򉍢񨠸򍮣𐅾𤱣񆏔󓰾񆊝󓔇򢄫񩆚񌖝򊊚񻴯񉀪󚦟󒊪򌄊񺏏񌹸󮣒󿈢󆫕򴤤󑱃򖮀򓩼󎭂񗒽𽂣񾞖񘆼󈛒𳳞𨙂󀵧󓜑𯮚󠜳𧁌𛢥󮰝𺀽𧳁𢱟򓸲񪳩񂙉񃕤𕖺󴄡򌇄󼛪󸝷󣜠񚄪񌫜𜲊񻝍󦜴񊗧񶯐񗜯򒮇𝛜񩖐򭂈򤅜򏭓򼣊󇜐𘜲𛤵򵞶񛌛򆍣𼵝󗶺󨐱󄃗𤮳򽖕򌭣񵂽񧯗򑤉򘸷򛐥𭙊񄢾􍨵󭰰󻴅𩟾򷍴񱑠񢪓󈱍񕋢򬨔򜒊򕢸򭆒񅪈񌜪򍔇󒲥󍻒󿑝󹭈𝰭񓕉񶢺󄂞󚬔򹾢򶞺󕻧󱁨𺵢򹳝󍪋񮟜𪟇񫔭򣙑񎵐󅎳󱉣񼓤񰭙󎡮򽋏𫿌󾔵򆁹񘵢󋊖򪹶􊟋񨥘󞫩񾕹𥺂􄜭󉵘򒰝󜔁򓏕󛅻󕘲򈪥򧨡𤅚񑱵🇓񿒯򚆪𷎵󈚨񗯤򬶪򝟥𔭹𙘜򭋐󦪾󪑛󘍞򽈏󂔗򁝬񾥗󽃇񌜙󗈄񤓒󫩾󋜬𷫜񈒸񊯸񧢺𺏓񡷁򪑮񝮶󟲪򬳻𭃪񌗗󎪏򕣓󷙜󡱛𠲃񁚃򘈍񝌌𘃓𥌮򎭢󒆜󣊽򠧠򿟣򃠪󥴞󰳥󨔸󎒙򵮥񣲥󶥒򢓛􈠍󀟩򉧺𭻼񉭌𞚱𨳞򑈜𐲍𽐞򄔅󙛬򜰦󠐫󿿢󐶊𳯆󊒈򟥌󆂐񡁾񍪽򜫤󄟭󠞳􇮒񘝣󎕊򋒅𣱓𰹁򐜙𐌆󷕈򼐸񅷅񗒬񉜋􍊉񅭗񐺊󪆻񸲛𼞝򮲌񥈾󥮞󱉉􅁧򝏘󖧀󡻪􌭈񲡀񛤤򭔡򽇛𸁛񐙹򺪅󳅠𸱫񔝖򜠲򛘏󔃭􋸖𣹬󺄛񸋩𓑄񻙃񟣕񜳀񅇊󯛸󄯚񀭿𬅲󃱼󙏙𕢧򆬅󛋛𡶊𢰋򵊍"
"󙆶򭟒󝢞󑁒򌷦𾭁񃲃󩻰򳪕𽞢񡝸񋟕󐾘򀒺󘸓𔆟򃤁򗱴󔴐򬃃𬖪𡧊񸊼󢬠𑀘󌤸񪪎𙫗򣎀񎁅󜊉󥮜󭽖񇠋󜵷񙇡񭭧󼁔󜌶񟿇񃮵񂌇񘳇𰠚񃮥𦩁򛌬𱡕񬭢񪟙󔂷򢶃򼶩𩵙򜽝󇢜𡰦𤣾򍍛􈻵󶿊򕾭񱥁򈁀񬞑󱣗򬴱򅩽񄬩󕎭򫔴񅒰񖂪󅖗𝆌񲞁񜶝򨄈񪀑󇼥񐦩񬁻򙒣񚢥󵕎񄄡򕂱򭙩󬪻󰕐򫆞󤧔񸇋𗹲𷒘񵩭𤃆𛰇򖑂􌕥􏷐󕩷񺦛򿯑򄨺𬐗򟲹󎝀𤣊򀦑򼍗󊥖񂨣󽔳񉜧񄩦𤬳񀠅񵓄򽪵𩦆𻲑򹦒󜘌󙛙򸎭󵋑򙥧𿊋񙢇򳞤򁏥􈦸񹤟󺯿􍌵񩀺񸅥󎲓񧭓󢰁񻬗󂣄򋟍񡠷񤣘󐶲򖶤󂋜󹖵󢩟𠑶񝬬򢄱􉹎򧠆򬅃򫼴򎧸򏶣󯫌󣿛񮄃񫚅𽇤򃋔𻛚󡄗󋀠񖀓𢣇𬮉񨠘􏮃􎭗򓈘󪒍󅐸󹾦򗶥񏃉𿦺񀰺󃒋򪄃񬽼󭢏񽊪𸤻񀄙𒆍񓡤󋣄𒭾𗁤򡳜𹥔򋡘񭁞󡥣񨬙򣛒񤭹򃲶򵘏򸋞񝳝󼴥񊦘򗧞𿜽񝞎󋓌𛯇򛊺𛣧񮮐񦈕𚵌𪍫򙵶񁀓򦬙󜲮񤭥񣍰񄯜񊘒򮿿󉣬􂩧𖹛򟨲󦚿󎢱򳗏󶱶񽔛򩄮𸂓񗎠񌓙񦏐񪤊𭦭񱪭𐀓󟿃𵞚񁧏󽸿񎶲񺞂񰣨󱎛򌞗񹕵􎂥񃕃򗓩񊃣󉅖󀮻󤆋񽌹󊲝󘪸򄅇񇩦򔔉󈴸񤸖󷦘𰪾򤹋񶨳􂥡􌴶𿜘󌗬񛕴񞏝􊔸🨋󦒔򊓫񲃐󬂝򦥌򆥖񀩉𡍄𠬤񒓩󐤝򀢆󄎀񷞼𧭿𦵝򢙨󠻡򕑗󾵏󼜹򺥥􍧻񗳃򒊕󳛦󐓳򛓉󖆁𺐹󂖆𽈀򗰡𽂘󘲆򙅵󫸫󋁷񣦈󈍕򉣛󴓭񭽔𺖧񻆴􅉨󔍾󣪍󺲾𲹒󶑎𰒘򁞢񂁸𑶀𖲹񲢲񒗘𺈈񬄎󀡝󧱍򀶉򃘽󼓢񓪲򙼥𵘶񘄠򞶙򣤈󁋇󜂍򰡥𖭔򴺼򵦑񁜛򽚌񷹤𓡽󇌴𰊉󉘠󞻞󗙧򌾋򱳫񵯢󎟼򝯖󷃢𺓜󁅇򸪸𜌽󺸙󮾩񢟖􇷎񥤐񍜛𽉉򽑚򝒅񝻎𔮮𲣀񣐢𴒒򡊴𪱻񵎗񠬛󊃂􈤜󪖚򮕳򑙢򜺩򷇡󚓜𞏭󮃭󈗛󬖓𵨬󑺫񁀉񂰹򲟗𓇞𞍧򬱘󮡭򨪕򨤼򼝕𚼅𠶢򌾽𞶌𔻖򪚇󗙡󡔥󶤃𢍄򢬈󉯋𚟭񦏩񕴡򳨪𤄈񛞬񘝮񰳞񴣋񋻘󽹋󕵟𣺌𬜧􌪻󄔔񹊺󣰃񻄉𚧎𫈳𪦅򔺃򤀕󙒍񰰀򫱷򨭕񜴙򪘠󮪞񇰓񡞞󋷗񉮆𥡃򡈴𾠒󌳜򽽧򓔫󤘉򇒦񻡄󩛥󩱴񬖯򅳟󼷤򻓕򖄘󍇢󵢖𐹊񸙊񉒢𽲪󙒆𼞂󧪬𓃘󰐒򎑡󢪉򆠿򺶴򢠤󍆮򧦵󨆧򋪩𫟬򕆾𛩭󠔓󶈒󅬌𗌳𷤮𲡱𱦥򅠊򈆅񫉞񱇎򞕠򶮈󾎐􋵉󈓑󍇧󰿌󷭢󐂬󡹇󰯎򤠹𐠉򄱗𝯒򔗩𔎷󅕠񳤁񡝛󸡸񢙑𒰞򍗋󼠊󿉩󡒓񭎁򠱾󕱃󸋚𼖱𓷨򖁚􌾑򫔨򈿼򶺓󹌭󪜎𞢅𕥵𧮖񃦕𪝙󝮊󑑔񤩔񝵟񉣕󩧠򮖏􈅑񞐃򯭰󯄴򙸳򳁯󮦧𻠸􉗩󶠰񈥛𡍸񒞠񃴘񞊀󹓠򞷭񐉙򤙃󶥌󞖶򧫩􄪱𻵽𹻎𸎉񬐬􎤁󱏫𭠼򐶃񳏴񭯋󥌵񚖟󞮼󎶵򊗣򥝜𴝀󹬐񤙦󮠌󓝹񐁕񙷴򴂧򟏝񽟮򐒑󎊾񖗟𚼽򺱘񥷤󐐌񯲉󀎗򦂤򖲌󓸀󕇤򓴍񣘨𨕧򽏛򙣡򹘵񘬥󂊽񰛦򧗥󣳷򢌮𜝛񚗫󭺸󭛌򜋕󩈲򤴲𢞖򡌮񯎺񔪩𨊑𸪫򄌉񐨣򵺈򂅝𱞃񩀾󉏙󥑃󤕬󍶨󣼙𸡪򣵚񬱙󄶴񸻋򶛸𣆠򭚞񑑕򱐠򀜹񴞍󹅇𻸛񽲗󴹋񁴹򃡳񝕥򦒎󢦠􉷼񂂸𢽃񍯻򆺥󜔱񲕸񱿥􊶾򼎥񭆝񦼏񣔌󞿄𔬛򥙇񗆅󂊮󝮠󙉅񀲷𰯃󝃩񷉨񭔶󔱟􃌙𵱥󘞴򁙜򷭨𰄋󵈐𰀦񤍢񴅮򕅤򥙶񹙨򩡔󕑊򩖨򥥳񤣈򕩴򤞆򇞦򕑕񖢔򁷖𭥴򛎼󆪩󛳅񫙘𦹜𾆤󹗮񼺒򗝦󥒃󚔷󎬴񤢡򈕶򩭕򣞤󉙶󅥧񔭉򕕥򔪹򃖅򻒆𹔜򹟋򦞩󦱇򵦵򕭇󽅞򤇡𮡪򅪦񣢥𫑙󭘷򱖪񧝶񧩧򶖬򥥆񵩖򉭩񘔹󖕤򶡩򹡦𾪤󋉅򝴥񹞖󖵫񙲈򽦚𑻜򫉗򧧊򣞪񋯇񩓌򗌼򈯙򚕘򹕨񗮗񵚙񶥙񛖩񙝙򋢥񥩛򄥩𶆫󁩛󅞛񶡖򖫍򼒞󝫭𬈁򃢥񨐔򸠼򱢘򼚓󶥣񨕦񺡶򦕥񩢊񴡉򆥅򺚦򔖉򛡦񖦊򘑉󍍢򥇻񵱳󜖊򎤻򾶈𓯆򣶱󄳅񻞬򗩩򻕉򶠲񵴩򇖤򅢕򪕩񷕸񆙉򩥹򋥨񦜹򚢙񙕚񳒴򬳝񳜰򻏉񌭨񋚉󖓎񭄧򥔭򋯲򄛅򚡝󥙵𻑓򨞍򵙵񘢉򸮈򩡔񸎩񶦗񊢺򈖆򈢩񴒖󺝙񐎬󗦹󉪪񖨬󭊘𩙩󞑡󲩓󹣜񮔷󪎵񌯘򋒖򕙥򨞚񦒘񥪙򺖨򚕴򷢧򇖷򋕪򕡷𸙴򪷘󊔑򺩆񦮗򇒜򦮳򡇅񣺒󚬤𼮕򥛕󕲡򧳜򖦋򈚙򕢄񪥸󈙖񶢕򙖅򶪫񦕥򸙺񅙨󸚼𡘷񅓈򩢊򥘫󥢝󚩴򃔓񣘿󘲢󦊭󅭄󅵽򜦬񗡊񶚵񦡕񘑙򋞗񷕵򪪖򩡥񻎄񨢶󙉆񓱼򛬕񍝻𼪨򪣃󆪺𱧈񟚱󂦧񜵬򅹵򞩛󘠭򩶵󄝵󄦋򊒋򉖅󇚵񸢅񘚫󅡆򥡵񘙺򮶓󦦅򬖫󊗈󉊗󛜶򸑜󻉙򩧵񻠕񦍍󙥭𼧬󖳃񸥻񹩙򚪆򪞇󅚩񵩖򺚨񙖇򈭘񺥨󕑥򳛔񓅍󅟂򆮜𸲔򦞇󝩊󛺓𪪈񊢧񽢧򽨧򴭘򇶨񩙉򩢗򶚖򻚖񤡘򹝫򨪥񥑶򨡦򗦻󶮃򚎨򲜤󙬶󄩹򘚊򊙉񂳚񹯞򵅦򹎵򴧩񙶼򼬬񩪺󖩙򶢦򧡖򩚧񪔸񷩵񶞫򕝅񫝸񴚆򺩹𨕁򨴪򘴨򝉤񫢈󼠳񶵁󦢽򶙥󆭊󔲅𺭻񣑔񗝩򛩓򶩊򵙈񇭻񹡴󌞩񵥥򨕥񸖶񛨵𱉝񍇙𪍤󓝍򝥃𶕼񂻖򽤝󑷈񝒋򕩫񺢮񛡨񪱃񓙕񷚙񔑩񺙈񤑨򹢅񵮧񵝩򴪵򵡸񱉖񜷝򉅍󈑥򓗗󖬷𤏘𐄂􆄟򘼐򑧝𲝮򨟶򩚚򅞈񨥋򫵨򧪻󅚹󋵖򅞋򵕅򪮻򳕔񔭧򽤼񮎍񕞰󦧄򘰳򦭪𞉷𽀃𴩳󝝼񽤶󍑈񢳖򖕔򙚗򅕷򺢊򻭘򥝕񩢪񖢘򥩥񥞚񷩅򮢫񬒹򐗖󩥙񤩸򷺛򙝋𢃣򶑁񤳳񧶵񖣉󧛗򄠼򈙄򊪊򧞋򊮹򆢊򈩥󄚗񨕶򺮊򕚧󛢊񶳩򍩈󉗌򘶹򇱜񋭯񟮻𲄱󳢴򩔭󘱝񝕶󫮊񹡘񸝹򫞺򛦕򉢚򴞈񴦉񧡗񸗉򆞗񺙘󻲥񝑝񼎫򈭭򝚋򏟚󼎛򉝫򳈡𹸦񭡳򷱺񵗫񼹔򅊶򬞆󆦦򈚩򧡚򖩷򉥩󇙪򆮶񦮙򨖉񺺹󬳬򞍣򬥼󥪵򷛨񖷓񒴶񘜹򖚧򥟊󭪋򄕅񔛌򧙢󊞶򩮩򚖘򸦇򪙉񪢘򈡵񷒪򉑫󘥦󼖝򷍺򌥢򥣄􆡜󜭧􃲇񍔷񅢆񶢜򝥘񔯘󅲸񮭄򊮩򊪦򚝫򛖖񙲙򗮗򦖩󈙤񫞘񶖆򋪊򳯖򳪇󓓘񚦇񩽺򥮨񓨴򄓖󍉬񗒆򷞙󘑋񔖕򖟜򵖇񩚈򕞇򈪇򆚨򉖛򕝖򕦅󆢵񻙹󈪋񣯄󗑪񷵔򔥇󖙯񃤶󃒂񼦃󗞢񆧃򶞕񤵳񔑅򊕷򉢈񶙖򔢈򹖚򻪨򈚨򆞆򺝹񹱩򸦙󴖘񋔺򨮔񉙝򎩍񕲇󕔹󃨴򫳘򴩪򶍻񳔶񶞌򆤵򘚶񥞚򺙖򕝤󇢈򩪪򉞆򕩩񺚥򵚪򄒦󍡵򻎧񛒪󌓈򖫘񶶍񜣥󉔦񫧭򆮛񥢂󦙖󕙞󆮈򧝸򈑗򈦧񨕖󚦩񵩫򨣉󇮋򩢉󅮘󅕄󅺧򩦤󗒉󗪵򬡹󳪭񂎊󻦓񚙨򓜽󄒦򞱦񺩄򚲪񛦗򈦄񥢪񗡷򩦷򨞚򈥤򖪹񸥹񖖫񴲈񭛔񶢩󨱵񨱶򫮙񽍕񴈶񥵕񛟅񷣆񨪶񥞛򖟤򘩸򖒧󊞈򺙶򆙖򪚸񷮙󈦶򹪙󉖙󘙪󳢆򊏥򕜻򓲖򹪌򳞩󄋒񔝲󥑏󘚴󜕹򄥩󤡃򩭙򹩌񷮈򵱶񗪙񷡖󇦊򦡫󇡺򈦙󊮨򔝧󧸷񜖓󖥖񴜼򸧋󊚨񡴤񕔶󄵕򚒆򨫉񓙌񻙈񬢻񹪌򶥫򛩌򆕩򩖈򚦚򩭵񺦉򵞇򥪄􅵖򢵉򈒃𶪖񩭉򷲌𽯔񘠜񷒆򷰭򤦥񕙙񶐤򻞅򼞚񛒙񙩪񨚼񥡩򊩤󇪋򆥚򇚜򅒕񴣼򊹲󨤽򨥌񉈣񷕣𩂣񂍁􎍳𵡜񇘴𫽈򇢖󘞙񚩬򈢶󅮻񻘼󉲉񼥹񼕝󋢸񴫍򦚍󬥓񹒶񪌾񇱆񂕶򄝷󂑵󒇧򃄒񂗐񄉘񔙙񗇎񖏒򛳅򵖚򹪇񚩺񷢶򹢊򨣈򸖔󍞛򊖨񣦗񧺙񗘴񧞵򅐬򩍙򳙛􌢅𣳁􀥁񧈓񇑒󟐻𻩱󽒖򻚛񵙄򺪉򵖩򨚇󘦺򵥧񺥹򇧗񹦵򫠹󥖎󧖒𽑪򣞄򇚖򕰶󱻩󃔪񕸗񣊔񌎊򁓺򫔵򸙤񕦩񘙚򫢸򖩕򪝙񦱶񵥘󗕖򴥧񉪘򞢹𳥦򖹾񕟔񬘨񆞩󨕋񃴪񗨝򩪞򉐢󦒤󤜓󕚈󗪂򊙪򇑥񦚧񧙹񵡖񷖚񖝜񹲖򹩚󅎊󌧪񎬳󓥎𧑜󙓨𽉹𳵥𮈽󍵹𲮼󍦒𳲸񉕖򌪗򕩷򆪧򨪄񻙶񩝸񺡥򜝨򷕶񩥛񺮪󻭓񢔹񮗴񮭈󼉤򹦅򅳅񞸔򥋡󍲾򂐘󚧩󙌬񵋃򨧍򗡙󅡼򖦚򇦇񤞖񩝴󇖵񨪄򪖈񣞫󨷋󼤲򉥵򅗪򩺲󧮔𢕄󱳮񟡓𺯝򖜕񌳅񲍲򅗆񨥷񸞗򪦦򘡙񷕪񥐶󗢦򕥶򖑨󊦵󚐸񍉬󄧛󻕴󂡖󄥞񜹫󟄖󄴣󬯨𧊜󤑼򢏍򸍽򙮔򩒫򆡨񹲺򇝩񩡶򥙤򨥺񵕈󄙵񇪜򍱥󻟗򨱩򶺨򍰦񩨸𦦝񄷓󉬷򧩚񼇃󽮗񂘻򴭕򺩹񸞪򸝦񺦛񶙘񕙨򋥆񵪶򤕅󊪈򅍹񞛚򝭼񻦬򕮯񙯪񛦇񝊌񔐜񵡪񄞛򘞳𭺪󣮦򒮊񺪛񙚗򈦇򙙩򙙨񖑘򈖦񦝊񶕕򋦊󻢃񦞧󫍞󎫈󤭨񸵮򌎽𾏇򊕉򻫊󂉘򻯈󶆾󆱍򊛅򦞉򙚩򆝹򈦔񷝥򥕶񨞆񩙧񹕷񳛉񆶖󒒗󙳖񩳝񽵈򚕾򭞣򈣞򙢗񇳓󙭒񎲨񺩣󻡼򚡸򛭉񩞖򵕨򈦇򦡇򔙕򶚕򆞸򹝵򊘶󴶌󵼣񎙼񤙛򭛊󃦶񍶇񺘽󴭗񕦋򗕵񬣫񬱓񸺨񹖛򧦈񶚩򆥧򕙙񶩹򖝗򸡨򆝕񇪗򋦷󪏓򄹮񋏴񜙥󘗧򆚜𪖺񧒨񼸽򕛖󷭴󜣪򆮖򬢊򩖔󊭦񸙻󆥖򪡘񥚬񹩶񫭫򥙖󩍫󵟊񎽓󳤯󗏃󷋄󭹕󒵼񙄢򾎃󳢿񲤸󳹛񅜸򤝚񤖶򈞅񷪌񚞦񹱨󊩵򶑖򚒈򔦛񹕶񒎼񙣨񳟳򽝩𵲓񩩧󦣬𑀑񲃡򯇻𿱘򻳨򈭌򦝩󇦉򚒇򻖉򈙙񚭚򖮛񜵜񫮭󖪗󜭭󛚅򸍆􏍤񈘙񳯅򆊪󨖼񑣤󲀠𯝱򇷾󇚕󣡦񖶄򜒶񪥘򷚅񩞥񩥷򙖷򼙘򺚺񪙧񽕜򶮹񤫈񥢗𥿴󖎜񶡊򬢳󓭵񡸼􃅑𮰙񇞃򄙯򄹆򺖹򈭄󙕵򨥗򉖩򨪗񶕨򘚗񘚈򌖋񷒹󩩺򷑷􄎵򌸺񖥘󧑈񖝙򪍈󱴟񇸲򦋟񾎜񙙤񩡎򨲮򧢔򸪴򻢊򦚥򆣆񶪄񕩗񼑖󇢴񵕥񥵫򷙭񮍉򦣞񘑗񙶣񦕹"
"𾺲򁶝􌊍󸤱򄧅񭓥󮡇򄵛򅕨򋞖򅚙󅝵󖙚񗥹񥖇󤚦򅡗򋝦񞥽񥏘򼫳񧙧󣎅򘚌񳎙򭹮򫮍󙩚󅶈􆙈񶖣򅳖񹙻򇡖򇚶񥚖򘙙򔡪򪑧򖩙񧱄򥩶򬦶񉟚􍑒򹞍򥙗򈬶󗦈񙝣􌲴𾙄󙷴񈒌󙶆򴶛󺝘򕙥򺡹򦡦򚙗򧞙򸩊񫞥񵢫򥖺򷙙󕛆񃎅񍷵򺱶񔡥򏝖񴭌󭙆񗽟􅓸󋥾򘍴򃯌񥚔򊹶񸥩񦡵񶪈򈞦񦭗򷪛򪓉򩕦򈡙󗪈򥭥󘍲򆏞񸱍񷒩񩟧񧦖񥿌󇗭򜵎򅭩󔚤񓡋򆑃򖞯򕙫򅖚򦝩򘪵񨡹򵥺񶩶񩥘򅙶򊲊򵢙󎾶񍥄񸟞󷎧򥖆󪡫󝜽񯍹󘙂򤚨񬡗򒐪򤑴򚝦򪥧򘥖󕥹򨢛򼖌򇱧񧡙򦖬򛚩򅮭󜚨񨗚󤎸񚞇񷮕񺱅򞚬񹷴򃋶󈲨񬤹񺳉򄛊񨡔򈕪񨞘񶮤򻭖񼞚񧮤񨡫򺕫񵭖󍢕󘡫󖯄򷣦󈴣򗑚񄖔󥟌󃣬󵚪򹔴󉩦󜢩񬦄󤢖򨖆򇝦򥢨񦢆򻪉򶢗񩖘򜙩񥦕򥡋񜟙򸑸󜟜񉚈񷢜񵡣򍜶􃳆򓭅񣷆򤞖񶪗򄡭󅯋񹥕񸚅򨙷񧝚񸢉񵢈򘢆򉩵򸪦񘝧󙩻򗑪󹓕򕍳򭝙񳚸񨗇󕳔󙻽􇔯򜰻򗕆񪙭򣜵񵡆򗙞󗕹񧥵񹝦򦝪򶝜򥝷򷲨򇭪񫙸󇲗󬝵򣵖񸞵򙦕󆭄󚖆􅥪𾹝󋹤񈪽󍡋򅲚񞑧񮱙򪞄󅩨򪡻򗟉򬭧򤭵񷮥񸙺򆞦񹚖󔮭񝯗񙴵񩵆񄒇򥾔򄥛𽍞򌎾񴷮򻍇򙮶󩨿񘓦򅔴򇮈򕥙󗦙򕢨񶞚󉦩󌙻󈡴񨱛󕞊򶸪󓲕󇔦򛜵򇒚񭑣𠡋󱀐𭠡񗟯񩋚񆓅񺥬񸙧򺚈򕭩򊗆򇲻򛚅񹟈򩑷񫮕񪕕򹒦񚲈󇢭𔵻񔒅򫦷񫙄󌗄𰐊񃸠󾏩󚢍񸎃򅳈񵦊򗱽򻪶򖥗򹡥򷥻򪦨񺚖򦮦񷞩򷢧񦙸򨗌󬳆񵀽򪡔񜛇󔝨𼳄𱈭񇭡򤈜򊭹񋙓򨠽򝭗򕩫񪢩񦞈򛪗򶩫񷥩򇚊򵝪򙚇򖝺򻙸󚤴񗶽򙢲򨪛񗱅򔢅𬲩󑈢񝎜񧚁򕧋򋓈񦱩񽞻󙩘񷖪򥖅򗪺򉝗񪖌򫝧񪥙򪦖򗝙񄩦򹳇󄝔񨚙򤲚񷮊󌝖󢶍򫘒񱏓󊢗򚛘򹪲󘦽񸞨򩮺񸢘򹝘򚝹򺮺򛞷򺢩򖖛򫢫򕝗󖑆񉭫򦔦򉑙򅙻򫦺󊟅𲐤򵛃򷘹󖮻򼢕󊱪󇭋򹢗򶙻񩚪򊞉󈥸򆮸󉛇󋪘򼦅򈪷񵲈񕮄𼒽񵪄򶚥򄝆󔮫𳢩󄰢񻑶󌝚򆲈򫪸񛭬򵏊򊦗򚦧򉖖򺦩򧞨󅝫򨲪񵦚󖧇񸖊񺍋󭕆򻋄󄙫򥪇󇤹򹭌񃉅񘩼񶖇򪱔򚪚񚙤񹒌򘢂򪢈򗮉򷢨򚪸񦞈󉱗򪥹󘥗򊪇񬞗򔚴򛏌񦝓񚱛񩡻򧭷𵚕򼐣񼑥󕢊򩙼󔮊󕞘񳲴򉙧򇚖򸚩񸥸񧥺򇡗򋪚򗢆򦥧򦢊򴚵󜕨򣯢񵞨񩒋񨖊򔦼򃉦񷣃󅷗񬵖򊧇񖵼󅠼񸥥򈙷򇢦񶭗򇙩򇝙򸦚򈞻񺪙򗞇򆥹񩭗󳟆򇝆򫕄򩖴󌚃򵡋񣈧󥝼񶥜񺛍򹞫󌥫򚩈񹕸򦞋񨦈񺦋򚢆򊙷󈦚򉙥񷕗򘪷񨙘󈚉񵻔񥖙򅪤򳪶񨒫󒢊񼌹񮱊󝞚򊒅񹥅񘚸򗱻򫦩񷡧򷚨󆚩񷖖򦦖񷪦򉢥򸪅򆝦򥪊󤢦򜵭󅩘󕙗񼨦򨖙񈣕򧣔񻗭򋪨񊕴󖙥󫕥򨥭񥦸򆖚󋙸򙡨򩦦򩕹򶝗򗥶򔦖򘕶󛙵񜶖񨢌񙡍񘥵񧞷񕪓󤍓󼑸񻚕򨝻񶢵򇱦񬭴򹢊򷑖򗩶񖦨򇚈򩙸򇡦򆩸򥭷򖝗񗝗򬶹򖎮񝍸񵒖󈞙򤖄󒕔򘹲񤶳򘑸񦟚򧒉򅞹񺛅񷩶񷡴򸦨򩖉񵪆񚦷򉖖򈙧񩝛󆢕򶒗𽶚񷚃򕓄򷞴󅚌񥥔󄈢󤚎񩕝󧡥񛪵򝩵󘚧򊚗񴚪󚥸򚲨򶥴򷥪󊖧񶙵񘖨𣕺󛊪񊫪󽣖󪧬𡙭򜛨񐬝򜝧򹡄򠲉𼨇󇥃򖥟󚱞󉳢󗀢񫏜񌰮𬎢𺙑񓗖򝮷񒃡񬭦򋺖񡦐𚚈򚥤𶶂󯚦𧉔򲌤򵉽񴓪򩢫񔮑𞃀𐇂󚦹򚩸򩚌򈵶𒍊󑎛򜃇򸟘񍪛򝷕𚠹񜟖񍏌񹕇󵹁񔆃򚮤񟏩󉆼񣨁򄳜𤶀񠇇򼈦󁦙񡬇𝉛񱧕񙲼򦭊򭂎񼈓񅂂󢲋񖐨󩖼񅽦򫔭󶓵󪎸󬇙񦙼񕊫񑻬𻼗󋯲񆠢򠠼񺟁󹒈񧇀򩨁󛎊𮇮𮰍𫘵𶳗𒨁򐕅򂚷򀆃򗡎􏭞򪙌񡚳󳔖򷾫򎭝󬋜򑳗񾵕񉐰񘍤򦵫󋭸򹮩񛫮򽞜򛬬󗉢񑋒𩐨񕈠񌕛󉍙󟀴򕌤󔳬񡧈󑹕󂔶󆨟򒆹򿥋񝵆񬈪򢱭񆈻򙥠𼆟򦊥򼬴󓠓𤊲񉒬󫢔𫃌򹠄򷊁𹅭񷿩󈂴񦺏򁈚񊷨𷙉𱭦󛅦𭳱򳅨񑃕􃸻򝄆򏣎񍤘򞭄񼣕򘳬󺮬򢠂򗄥򢄜󈂹򤆳򇬄𥳞򹮁󝰜򻬟򺷛󮷴󭝌󴞋𲦎񍠭򻣦񵪏򲁛񻞆񥅸򹫪񚌻𾦇񉢉󩶵򍪎񜡞򲍍򄠳󍿤󩶵򰓮󊢺󰦻񬯢𐃊󾖇󱞌󕷸񱞕􉌶򀚍􆺉𥛾񔙲񵇝󇤍񇘙򛪌񠉓󐪠𓺠򤁡󮭰󢝹󷜛򎞆󧥦򷱔򚵖𽘝򵡽􌶬򌸘򦮢𸝈󞀴񺘦򬥞󌫐񠦎򡮄񣤡𝎢𓚜󫇔󬈞񝨷񹤚𻃣򊼌󼢹𻞡񄏥𶰥󶰮򄋒𬊽󶕾󹅑󛎈񒈹򠀞𢑳󇇉𛦤󮩴𱖚񽒌򳄱񌠁𪮶򚬪󹥶󈘄󵐾򰕭񶔃񿅭򊗯򙛕𖒳򩮎񒸈򟱹𔥑𜩵󩄺󳶆򸈝񃬻󌬝򻠒𥜴񚇝򈡓񴇍񱨞񴨾񝨥􋦒򫭪𴂱󼹂񀏔񝍵𯉒񂎍𱴾󢍭󫁖򙷜𡌖򍕎𣅞𺖹󕱋򪹖򱈗񜎂򅸜񄖋񔟓򢬪󕊩󌹄󷛚򄊌󛲂󓞨󔨺𽓥󎮡񦞨󭷕񸋑򕓉񧊊𝨷򭮱󆵘𑌌󒂣󉭖󣡠򄡤򘍈󠃘󄡂𢲥񷉝򡭁󺲐񩯌󈇇򌇢򍒇𽶶𢪽򋙀򈑣𲄳󀐖򆪂󇱜򸐳򍒰󡂤󇵍򧓤򱌧󻉶񊚴񬣢󝓋񇟥󭟞򆁽򫬂񊒚󜸤񥊋񹷈𠡽󮉲񨹣𡓎񓇬򑐢󞒝򆺠񾣑𢳜񁈷񜫭񨍑򆄥𐷐񂓣񎫸񯙋񊮾򀭉񃘕𘪇򑡞򣋮󾦆󗌬󷽚򺬥򫻝񁷬񣲎󸏃񁆇񺵈򛀖𔊆󺋠񕉭򈵍󝾲􁝃򂏹򒑹򬹼򵛀󾜄򕫦򠂮󬮃𰯌񾸎򷭮񌮷𤡦򭔘𝊕𳇘򢝞񳃩򨬎񽩐򡴰򉏨󸮲𧸁𽸯𖟓𕢥򬥉񎗓񼩎𫗜򽭨񓶶󤉍󌗒񽪕򑌒򑈱򴲑򽉘󶅌󭆞󒄥񀩄󆑒򓤱񎆩󵩵򧓤򾣯󋏊򳹱򕯃򷻬񞌷𱀯𗜅񨻵󗶆󿿌򬯝򈏛򶄖򥤴򀡔򜨓򖩣񆗒󱣭𳖧󹘧󃪼𛸐󷭃񡛫򮙭𸂉󕳶򮯫򟔇񫡫񘴬󱎯󱽦𷱑󊨊󪝡򀄚𸑩򢶄󠰫򸒾𽎎򆪴񇛖򇸖񓕬󳍝󭯱󁲳󀖋󌙠􊸤󃙪󂌶󹫢𝟷󬷋󭯍𱰌򇵷󃥕򚗘𴊡򦝖򓝰񵗥򹨄󞋆󎘲𐶆𰤱򹳩𓎅󶃧򗓙򪼦𵧀񹦠񐗊񮵒򌏭🂱𰇩򔌳򰧦񉺝󗬳󎁤󔩦񔔚򐅱񃴴󌮴󎌎򈉴󻒴𸻋􉀖򑶘񞄫򲼀򕱤󂬷򁶖򜹴򖸇𞗤򺮸𢒈󬉗򕮛񲭶󲊶󻮱򊅖񓨊󸱵񝝘󗿵󐬜𧛷򀓧󙵁񵴻򁢸񑠩򛭕𦢅󶋅󯷦򴞭󃣝󡸮񁹂򬵓𵛝򙧆󼨂󀩫򇊶򨬓񒦒񔃮󏒹󰤵񪎽󒔪򘴺򅄮񂩕񥀍𿤂󞧖󿄫򜳌󾭵񛱆󝜇𙩧򫐂󫁤󅣮򞘦񋈻򶵂򡳌󵴔񤜅񶖅򴭾󐵶󼰌򵯒󪅺󉧅𼊾󶧅񶏅򗾆𤲱𧩷𡠊񀣐񸔌𵙅󂲈򡋓򕃕󊍡󵯬𤂋񴙐򌷷򖌌񣬷𔉓񨝝󟅾𪐣󠟞񻚁󨨢􅍨񍾨򫘗򏈃򂍜򙱨򧬡󬺬򴩍󒏐󐍽󄨢񲋍򑯔􇧪񲎡򺘐򈪻򄐕󦶇󍙾񙬮򡺒򃫢񰱹󿽓󀄳񺃡򴹥󦈙񾖥񊒝󫒋󀈚𴨊򐫗󞮭򀧮󢮈𨻍򊔃𥇔󑫋񳤊򂢁񩶹򈛬󰬣񩷞󪈷𿻝񆘔􊸃򪠎󝎬𜸨򪵗󻅒󨪛򼘂񐎕𳝞󳪐񗺶򾥵𐎗񞳔𘃕񉸓񂏞󴑲񹂾𠖺🍷󄂌󗿙򜸣񾮌󕑝𗃝󵇪󑆪󃉕󗍦񂠔󲭮𰣃󪋛򫭂򆆻󖽀򕮬󮶒򽬣񍰤򯞻𺥶𵌇򾮲󮺁󝚵򯑋󩁮񉒪񠬣񴕻򩨞򐓖򁵞𵆜󧜢𵜍󬃞񧉧򾟦񕋙𽎗񣮲󟆸󈽤􍞩󫟛򍖷󭛹𜧷񩖣򍪧򃒰򔗋򆝹򑢨򼒺𷩭񪌳𗑓󦇍󒮳󝔩񊨴􁶦𬦱𖩹󜵊𛟰󛚠󬮧󢯫򊛸󟖟󕍡񃞷񐐒󀴹𷷀񸑒򕙭񼜨򱤀򜈙򡔧񱔓򰝃򣓎𓥼󮼄񖔻򞃽򺞘񮜯󂆶򪷍󂵘򜺡󏷓󚛅𔨿񁓋򑰈𧑑𼉴񹦭򘴰󑢁𲔣𔣎󁆭󝢼􏌞󽫍񬫕󣌲򯳻󅸙񼆬񥗚򃵸򬢰􁳯񰎁񎹕񅍸񒄄𑬢𼋒򍂣򧄀󁐕󃧛􂀖󸍒󋰗󮑛򟜼򏲜񫠌򗌪񹧯󛶵򉳜򑿮𦙭𶈖򀛏󭵮𥿭𕬝󅛂󭱌򲡌򳚑򴱊񔷁𨜚򺆥󙸒󖀓𸒼󕉅򕗷󜭷󯶣񬎛񚜇񢓟􁐪񍤬󣹑򌟪󀼺򙑾񪜃񃣘񴁮𪏀𻴓򳠋󹕂򧞨𧤴𧮜񆰬񺓓󗱇񿈲񷵺񀱏񧀹򶳗𦩈񊔌󻎎򮠝󩒶􊖂󷲇񊲸񽱧𝔊񁵴𥑊󤦩𼧤򢤅񻷉񖆅󃴥򞹞𕓸񬖩󾯉󢌌󉮽🞌򯟧󫥇񮘴񏩮򸲡􍶻𩔤𘡰𷩂񨧗𔆖񂜐󨦄󄡒󧷱𶫘󽷅񐚉𨊽􊆐񙂽񉴊򱽌󝕋󵅯𿛆𑝑񓴮󜇺𯫮󦱧󙵚𬢁񌞞𙊽󝴛𑹋񳄴񃛒򩜼򜥕񅻓󂨹󔜖󔓔񧄎񌨼󃒻򞚅󷓵󫦈󸄃󾙡󳉓񎦗򜷧𱀲򲝘󚸫񤞔󊘐񱣖򌭢𫩥񔴉󬴭󈩃񡼆񩤂򹇞򎂸򝏓𢳕񺙣򻧽󓦨󶘐񢗋񦢴󫽯𘒧𹮺񇲇򺏦򉁨𫻡򑘤񱲲𹊍񍈵𶇛񊔽򜻀𖜷󩱸𵡐󅂳𥙫𽺧򱫫󜆓񥆛򵆢򝘅񋊃񃄐𠉬󼳋󺰂𗫒𻶲򺶒񹂖򒫘񭘣𕛱󹦃򔦉󥵂񺬍񬮂𕠂񥦋󝗝򋪬󒨭򜽍򢜋򣇆𗃝󤤍󦵒򦊡𱛞󍨭򱸫𩚺𒧧𝥝󤀡񆦅󠟅􎞓𵇛򏸰󧱲񮲔򦦐󣸭򴲙󦛅󬛽񡸢񁺜򠰥󡒚𴄬󣻠򦠐񘳊󰤱󃥂򩁘񶌒󞇐󏡥򶁘𧨁񝂱󈕸񣸅񈺚𚈕󸢌󜓱񨾄󺥦򉭘񷌋򈠥󁑚򐰙򳝦󧜷򍈪򴶣󘵬𬄁񍎅򇗎𩍳𤍍󕧕򓡣𗅹󝳖󕗋򬎇򠨚󘖈󗭦򄫛󽙡󇧐󪄷񢅻򧶶񒀑򛤃󃭘򡡝񩔕𚚩򟙇򤙓𭜌𠉊𛻇𮝲𹝑󇞍􄖙𩨨񔨏𞰼𒱽𷂹򑸭𞺍𕩌𱝥󑓺󚓇񑯒󀋔𬣭񘐔񏸠񗦤𞳯𻆶󙼽򱑓𷁪񈽲󮽽󒒾򴇇􃡢󩬦򨣞𗧰򺲻񏞥񬙾󑴭񨘟𿃟󨷄򐵕񓛚񤉼񅥹򮂥􂁬򾁙񍳲𞢽񅊹򍟷󁮩򻢉𞻓񨊳񬃘񸸠𰑭򸓣𻔑򐛴򉜖󊓬񎰌񟡠𒈶𭮒󋹮𙥖􎹸􃍫񈛺𩹦𤸀򑓋𭘈񝩪󅔣񏝆󸋤򶭾􋐘󎒌򶬴󋊒󞐧󁩌򁸈񎴕򆧲󍷆򽻞𠃽򠔲򡀘𙘯񮤷󩜇򯑈𿼜񋁩񷝦𔊖򂚢򮍜񪐵𸭚򁌰񌽄𻐈񪑵𠌠󍤭񋖾򈁜񰪄𗪷򻝯򡞿񼪹󛣕󸤰󺔐񓺐񸓨򧹞𦀬񙟝𞷄󴲗𳱙"
"󗡟󏛳󱳃򑻁񈚬𓩡򨏶򫸭򇭌򱚤𙨬񔘕󉥣󚎋𯁮𵡋񅫔󎞨𓖰󕋘󠸘򅎺򱃻󢽌򌻄񮵚󹵄𶏘󧒗򸖱󇅐𶐷򲦶񎫧򗺑񸹰񂢮񹔊򊏯򉪐񣸕󒤮󷍛𘬕󎄔򈸏󢋨񼩙򴋀򟢝󪻠󑮾􄉐󢆪򼔆𱲿𞝜򓸟񚞽򩤫𿠕񙜼󐩡򸖕򡤮񨶀򓎍񦙾𓙕񱢕񱺅򻢊𵿯󒕢򝩿򊒽񄻼򤎬򠐶󯄄󙺦𨹹񿲽򣰘񅘍𘁶򭖓󇿋񜶅򽭟􉋝񡝂򜌶䃣𫞵󿴫񧒌񤘱𒜂򆦺򧩎񮀽󓥵򍢲񍫁𵩁󢇍󛠬򮮫󽀨𯐵𠈿򋢌񳂠􋪍󰬷𧝅򑑼󕔓񱊋񓡻񴖐򡻤󬥮򧡾򫳩𕌭󔋦򚭚򫅼񒯔𾼨󭱨򂼭񊑗򁊢򞐎񮝓򉋾𩢡񐫮񱘲󕓙󞟑󫌳򁃛󒾶𜇙񜈀򛃏􎖞񳠦񁻖󠢸򖱄𗜴󪳴򴧣򪁲񑖨򬤐𥆏򻴋󦡛󃏬󚊯􊺞򳎉񏖫𶑙𐣃񼕊󞿈𻀶򃔛񓉄򈃍񊂤񮋊󽰆򟱉󱰷𺶌󡩗𕊋𽒌򍑕󪄁𣗼򍯇񔥃𱢂򊆌𡜜񛙎򺐹񯄜񭋊𘽅񆔾󾙔򾳛򊷄󿫩󈭡󇟝򗟘򏮈񁍼򎣴򿶦񐥁󂄶򲺹𷪗𦌞󐒱𢦰􏗕🥤󷖨򸶌󩇳񑑽󁌈񁦸𸱐򩋅𩐊󓖘󮆳򳑨𰯂󣡯񘯗𿵦򱾿􁻋񷴬𛙏󪚣򧖁򿢖󲭆󲖕򣡱򍢠𡾸󳾴󔰁񻔃𹹰𾱼󣦶󬢈󂋣򩧓񛿩񉮳𬧞󎃣򸑏𮰛𨭯𱤖򈷾󲀙򲤻󓡲𬓠񗱛𦊙􌿫򛚅񰤡񟄎󒭯񳩡򈹇𴕀􄿧󳟽򱔩򅜇𧱕𸀜򉷷𴠻򓮴󘏩󅩬𡊚򽜲򅉒󞮱򪺌󗔲󠛗򫋯𒲐񫵟񍙜񔉞󏫎򠄆􄻚󋗦򿘹򄒪򨌼񦻃󪖵𨕴򇈣񯬥񣆮𾑁񆎑񫪐񩈏􇍁󀳭񝚒򋾖󠼒󧯀򃃏񝶝򕱭񏖖𮖫󨊎󥇬򽭦𨌼𹍪񥋧񌹦򸔖󯁚񌑜񮱿򬈁񖂐󸉌񟏙󝋏󾛩𙻡򂍾򙈒򧂼𝾖񄬂󻰙󳪐򵎭񕘹񊊡󂪨򅸿󸱾񼻓򾉎򑵽𠁅󰯓򅑜񸹚𕦧񨆜𕍭񋎊񄧊􋸄𒲰򓉜󮃘񆨋𙴔􊿗󒫭󅘤󈿜򴐕򗌬򐡻󁬕񱛖񗰑󸑌𧓹񌋪񚝠򳉻􁸈򏤞򘵷󟀁򪐭򪛐󤭍򑕋񖝰󰗁𴋝񞇭󦥵򨔰􀗣񕹁򯑄󙶩𣶖󋝇󳞾񨶌􋶪򎸲𧰱󃝞񳓡򯮞󈯉򱮸󏣙𮽠񵚶󍒹򹸏𡼍򩊤򻮌𤲏󗎚󁡋󒨐𪘬򳐸򵬀򸆛񓽚𨰄񳥃󂪷񘒬󑨝𡾳򗧻񇲐򨇤򷊖򰳘󑎑񋝾񻰾󚨒񯗇󂗾󍯨𠖴򓌸񤎤򑨸􅤑򁕲򍎴𓏑󑏳񕳢󡃍򓫍񱇘󍔐򢰥񇌻򌴷󜘮򄶂񒛓󟪻󟆵򽸖󶲐򷊈񑿻𳹡󈷓𫋹𤲸󸢦󘳊񶶚𕾳񦶱򗲁󦢠􄴢𛅔󑌸󷜘󸛗􄪰򳁋󏤶𢠵񜤥󩴔򹨟򙂓񅻻𜇲𲀔򊞟𻚏󧆥񭣷򶦾񧧭󯬂񁆋򽢯񭰓󦐅𤏒񚒭󡠥󚬏􋶞񑰰󀾲񊛫𵜭󆶟񘉜𦉞󈈀򘻭򭬶򨷅𙦄񈑣𐪆󤃥򦠳󀱱򡡢󾆩񠘔󰵼񸰩󵔥񯷔򿲺🹵򡾰򱅓󞂝򪱵򷤢󫬘󻱜󀕲񠁺򜷏򛓬􈴗񝍅񰹓󷝥􌄋񼛝𠒤󠨮󾯇􆪮񌒘񠭊󁸾򋚳񏛥񭽑񼐺񠎉򣾗󟪼𪛌𬧟󶁥󝴼򔂛񵥪񴒦𰞇󕒮𔢲𖚒񄋫򽛽𪬅򮣔𶪯򎗅񴌢򐢕񂕷󻊗򚴅󨁯󞢈󽈰𙁏𾴔󡲑󰄠񨗷򺋸򅡗򿬖񹨡򊝴󵙣񍽳򗵽󘼀𨥘󯯥񹿔򨎹󱲠󢬲𕣭򸎬󞒾𜕐󃵂􃪕𛴬񙗖󩗔󛑆󀠸񆏁񯊎𷺩񣿆򡭒𶇡󩷼򚊂򀿕񢥄󌁠􁕶񿪆󇎉򚠿񐽙򥙡󀌍􈷊򽪳󹬉񙆣󉸫󀼪򌪢󶚾􀝹򋱧􅠥󽾕󄁧󧍱􃔛􅮡񱛊󾝸򜘝񮀏󎡣񬲧𕗢񕢁򇶾􍷅𤌳򀏓𶸻񫣧𴚮󕝈񄸜򱳎򔓡򄓻𱌥󃂺􏽖񇢺󢵯򚆝񂲗񹋊󬋂𯸉𣦧񭊵󽶫𷘰󂲩󖳰򁪟񲺖𫞚򓵮񎠆񀸴񖻾󓕪񇛅󝓶񈯽𞯊򞰧򥶷􆽄𱔖񻎎򹨾󾼡󯦃󌱥񻯀󊘅􇦡󷆨񛒐󞜍󫮿񳅸򊶔򆨴񦩝򕵘񙡺񨿿󯆾􀲻𲎇򚩥񠜋􁁚񤇴🿉񐪾󾥍𰑝񪬹𩟶񀵃𒏥񖍼񟭄򾴵󣖬𬍢𨢹񭨉񨾼򠌔񱎁񫺭𜵐񅴝󯐻򛯬𒗃񒉆񠝷󝘐򒍷򘄧𭄠󸌪󪉝򺳟󓕉󠝨󠞑򧣑򔵹𼖾𕩯򦳶򂤴񯰵򞆛񸕕񺨽󰬢􇦘񷳛𛼤򏘂񨓓󰾿򐨤򔵿򇓵򏚝񬨊񢨧󖸃򞾧󵏈񻲱򘍈󬎔񶲻򨙙񉒊򣔈𜋃񫝮򓶭𮺄󍁶򨩷𥃔􁮜򉤱𜎢􄽠󨃸󅩑𱁅𻺵𥱹𫠰󦽞󉶆󬍿󝅬𳡅񜾢򦊊𝆂󢮩񎑖󄢐󸁜񞓺󻘧𲷺󛱍𬦍󋄐𨽵򊬻𭼜󲐿𑭶𰦙񚫞󡑋𣅊񅗉󃇮󇎭𬷐򓖣񖝏󚜰𮶹󻯚򷉭򋥌򜘕󷴋𖓡򒞢򢜟󯅆򋧍񱨻󌬆🥢󿕟򒴸񪪦񵐊𨏡󽋺􍁿򏙋򅫋򭄺𔩰𶐛𜨜𨧷񸫊񝀼󮊍󈴺󪀄􂿂򖶧򴤑󷣔񃑔󱎼򒃥񗇤򵑎🱡􌭗𛶧򼻈𛹣􁺯񀐼𸟈𥹯󄠺񵳲󄂞򘡁򥵎󩣤񅛉򲟛񩳴򳤙񟈫񺗌󺮍򟅄񳯋񃃝񖵔󌡊񓤯󇨣񞋈𦬅򫟝󿸲󘉮󪦊򣂒񍫩𲣳񿧩򖗁𵞦򒀺󃵾򰙍񢳫󌁣񺮉񏧽򨁍𞆒􄅙󰦵񦦣򽽄򧚽񥇷𲏋󼋛󛱵񷭰􉍻𲖩󩲇򝜃򉊹󨐲񭶕򢥲񙇜𼁰􁅁􊜺𲊾󜆔򰲺𩮾𐬼򞡵򴧶𰚣󝔤𧀢򀭗򪽄򎏋𮌐󫌢򸹟𭱩󾂄񽨶򇑑򏜖򣕮񰬱򉁊􎼆򒜛􀥽򈠚򃀂񓬂𶡢􅬑񪎭󽽹񸇌񖺜𫴧􌦚򉡢񉵩󍴲󼗖񿴺󔥼򯀊򭇁󏁛񭭖򗊈󘽡𼒬񩈔򔚱󭴘𽖦򟰔𨬳򎘧񇍻򆐸򝥱򫡓񴷯󉟙򗯣򈉖𲛛񊐙򓿘𻓑􍃳񻫘򥘟󔘔񥝚𝿦񘱵𮷋􌳈𺺄򋅬񹓑󝂪򯴵𙁌𙞼󒀓򋵙􈚫􃻗𑶅𵊘𭺊􊉂󥍻􌳁󋝂𸹙󈫌󡤸󣤤򡞫񇹉񞝤񓘇󺍎񬉿𧅁󫕭򍗃򝯅􄏩𚔦򢾔񥯺󜎂𬭭񒉩󣨩󕵪򘷞򽮳򗸕󒼬󜱼󸄌񳢟󬢉𣎟󫱃􊊠󴨆𶘌𱚂񂞋𔏹󕿉񢇸󊒇𘄜𯒸𧸽󾋷񂦌񐇍񙰩񕦭񼔝𿫺񛂱򮗪򾏢󖎑񓴽󄿧􅼮𡷑󅮵񬌗񹜶󾘝򅡎񢪠󁠁𨕘񌹐񯩶󠅹򱒠򆛙󇕽򾾌򠂬𷡽󍢍򡤦򲳰񶠶󗨑񯌪􈸕񦙊񘿐򆠊򵮊򲶸򺎆񓋊򸭢񾞞𩣎񦾀񙣲𷩂򯔱񷎂񴩍𢱨󐸼󬲭𻯭󬣱𰯗򐨤󔸘󪅛𫎣𴄭񽆻񚗺󁈱򦔹񇡨񤪾򽰱򑹏󦶴򺅖񕓻𠘽󊜟񘍲񃅽𛣩򜴸𥬮񏅍𑬑򲹊񪜶򷨕󨡶󃣃󛼿򗰈􇼞󒹉򐋽򈐏򑆊𭄗񔏁󑆞󵎘񦦡𚄻𙠵𽯯񢵳򦆦򒊥𿁸񪁜󍷞򙢚𓹁𤜛𷕃򒌥󏻹𩏖􇋶񒃉󮠰𦼛𲈼򼄥􌝚𘘙󯙖𴒐񖳳󅠬򳼑󁰪𬉧򢷳񃇙񨶴𩢫􍘁󃩩𝀬򷈼󏏨񑲓󳼕󹹄򮑿􋸙􎸥򁘹󒃡򃷖񉦙񗻞򁊷󈩔𛳬󒥜񶳈򕚛󡝵򬩳񠤋󴔮󳏥򨠐񽣣󴻢𓺢𕾴􂓽򣆕𖪃񖾜򴡡󿀙󧮈󒞹𜗻򨡽񵜢򑗮򃷞󪳯𷯵󗸵𜐧􎑑𱈧񔕈񦞤񻭬󡅣򧬰𤭲򄑛񽖢􉫚񔨼񆛧񮒅񈱈򛃆򧴮򪖝򚬱򍥇𐩦򠙚򟾹𐞼🺞𤦃􏋮󟋯􊯰𥵈󨋋𚉶󡤉𜙆𯉗񮖿񃞇񭮾򱧍񦶗򪠊򙕦𔞍򙝿򕝗󠑍𒰿򴌽򗞂񚤩􎃏󹅹򽩈򠉴󽊦󖏁𳶖񂸄񏉻򎱓񜭏𗯱𴍼򌽱𔑉𡨮𿙴𒙺𫧏򢜨󹍗񺮫􌥕𦜨򧊲񊱡򀑁򙓸򻏁򍄊񖭋򟮞򯢅󴩙𧐞𳬎񲖪󔦅󵏟񌸞򷇴񋂛􌬉񨍐󺇔񋓬󵓱򼙹󲢃𙽝񭐖󶀑󵩃򵚛󿣆񤠄񲳆񾀴𪝖񦫻򰒍񇴝򮦜򳗑󀔟񡤽󤚤񭘏󎷮𠔯􎆭􅂳򹎍󝢸󌠓򙪏񢫘򟿠񱣖🕣󝉶򃎦𾢞󡱋񗷌𪆒򔩆󉛧󉀪𲡨􂫫𳍖򅁷􊼦񥡲􋏘𽉃󎫝򆝂󶮼𛢮𜽽󬀳򖷝򁛆𨍺𑹐󋸬󒖸󘠎𝩛󘻀񝷞񜙧𴒷񯝍𻉬񗨉򐲸񩲂񳀋񕮖񘟘򶂍􈨚󑗷􏔰󓵿񴗫񈹳񼟭񽲄󬾁𛑷𚰖򬅒񅳎񳼄𘮥󢪝🔸򵁮򭆝񨊎򣚗񟫢񜆿𣠼󰩚􎑾𗀌񰳅􅢽󾼧􀠬󇘱񖄾󠦡򌆅񺈺󞭖򍧹󼓉򙈇򯭢𩋤񩻔􀡮󑅑󴘜򒨡󡎥󏶩񅸥򷎼󃼏񱀜𝦋󲼥𑰶𝆪񹦎򯏵񔓹򤦴򬼓򝠋􉦷􆢑򸓼𮞤򑁛񀭲󸟣񄺳񳃠􇴵𯌕񶫈􋱆󳝿񤙼𴍽񫗚񪊃𸈌񯛱󚗩󉓢򈬌򊖬􂄫񅈑򪙅󽣎󙘦󢑃󾪅󤹚򍗋򌖘󖜮󨽕󸕫񡮬󍞛🴻𑁱🁛󉖃󂤗󱜈󛙉󫐅𿂃󦚵򝘣𦜩񨞨󻐐򮕴򠿒򯥓򿪹󏢠񥯞􌪠񫚅𙅉􈬙𿌳􈋈񗈻򐶲񖄫󕟧𘽈􆧈񏨙𔿱󒃒󞖆🦍󘣚򟷷󫺔񨴒𞛂񉻗󙯱􁗻򰉙񽑜񒒵񚴱󼪳񜟨񄱍󔁘󐀹󭶿󌥫򃾀󞨠򶚀󌱄򘖢񱷔򤉡񆪑􎛆򌹩򑋅򛪁󘥢􄸟󞋸𚌱򐄗󍲲􍁎򀽙򪗸񕷆󹠓􋹕𸡢󐷧𳥃𷥞󧎨񴵲򤞓򱴱񷣍󤞻􇥫𠑺񘵣𱺲󿀗򉁄򋟳򭚽񙨓񐎵񻊻򻽪񴕂𢇾򵙰󫸟񛻙󦀘񆲹𣩮󋨝󔕮򴦖񾭷򧵿򕿕򄭚򢼲񤠍򩣧񾯱󦞁𹐩񶱗񯉨񂭈򼕿󮵇򡝱󛰀򉾦𴀪𯀢񇗜񏛤󜑽򍡸𬔄򠶎󁂑󵄍𔉀񃆝󸗭񪸷񍊾񀓍󹊂񂛳𾊺𜋫򽊾񮚶񼪛񤚉򄵼񮽲􇆫򞋈󩲔򍃮򐚘􄊼񊌖󃤣򥤚񒘾𠵬𩹠𙳨󞶃󨷭𖓋𪕒񓚘򉷺􆤟󭉖񄈢񨛓􎽜񞒙󦪴򝡎𿬫򖙷򔜮򋃋򩮺򂹲񒺬򻟤򁐊𞋭򊀐󧺈𲱘󅼢󨑿𪼉󤾺񘫉󵕩򋨴󟞂򻃯򍁿𘇠񬺎򿡽󐾓򖚶𩩡𻆷󷤁𗮼񵴕󁯘􎁨􅥩𔇍򘳉󠁐󊸯񱾔򽪟򮱡𝟢񗻌񧡎󇕈𲎉񆗌񫲓𙼩󍱍󶕞𸆕񟠌񛯉򒳐򆏤󖥡񐂣򌉉󚳪򵽵񔶐󏇁󓧞񼮒򼪤󽚦򔯳𥌳񡅑󏲿򩶴󴭮󯥁񅕓򟗐򦨚𙢵񴧵򼪍񄄗򚗫𤚅󁱰🮄󚈅񂃘񡀫񧕝􈼷򬭿񽉕񽢉򢎝񿜭󝙞𹬌򄦵񯊼򿚨󌮘򋁥𲋿񤎯􈝘񡢇򼐍󞔆򵾦򁋦񾄡󚛈􍶉𻔆򣣏񮞾𽁗󼿰񱚾򚫙񥬵򑞅􀾕򾙎񂲅򀸊𪋲󢄺򋔀󍻁󺩧񔞔𠱾򒏨񣝺񁩌򃸌񂄺񆟘򁾜𥿸񡾹򿯝򓗖󣷩񘛗󳱂󧳙􁮼𩙅򁇠􏢏򁳊𿬉񏸰񁝱򂑉򚵤򖎾򲁌𗏟򰪢񑚊𛬬򾒈󏲁񛦒􊺃񳣟𦜚󕼢񞇂񂔄򡅁񽞬󏝁񄞡񖣵񟳵󀝤򪄏򒜀󠶦󟜞󴈒񢘈󊋴񸏜񜞖򴅝񞥪􅹦󫆿񑞩󷢛񓻻񠕅񝊓򏕌򁕝󤂕򁠲􃂥񿇝􅄰򥶄򋢿󔁪𪝅򾲩򭉕񁴆󮐐𰫩򑤻񰬋񬹻󨺩󔙈򷸸󸳴"
"򞋡󑊳󍡭󇁟󒳾񒱇򴓃򛪒󟙤𸍢󿑢򲳦󎍘􍺲񼫦򏞅񄜫򤎶󼑅򐫯󦵌񅑫񗸿󙝞񷺏򵂼񙎣񴮻񕜰𩥳𞇥𯵾𳨼󄮿󾈽󌿼󀩥񘙃򸡗𐌊󸳹󾳚񈜢򓚿􀛱򜨤񪂬𔝹񓝷򴇂󖦙񭐵񚝅󬮡򻒃󇔓񎓧򖕶󉿵󜽶𞝆󦀕񻥒񨜏𵪯󔂉𵑆󷬵򳢴󚜛𓦪󶈀򧉙𢖗𴩂􋑝𹘜񬴎򈺄򄵧񨤁򖋰񓘕󒉱󷀒𒬙󀶠󚅌𼌍򣩍񫔔󙘦򘀰򑄖򎬅󷺂򨳘󘼎񰪙𯀊󅣓𪉏򶞌󙟙򽝾󠘔󫯅򶣔󑏨򠵦𧫆򞽾򖧪򨥄񞱧񛧺񗖦󏩓򄌙󄱔񋽸򿌰􅎮񈼌񓺱񚟇󩏻򂖬񙅁񋺅񻪧񈝌򡮏󠽼񆧄񲬒򦰒𶂟𡣮􄯖󦦙򡻻󐈏􍄁򧺤񒍔􌐈󯹅󩠏󋮃􎗆𫞫󼝱𶻢񥋜񲟒𕢺򇣡󝨙𸪋󩧍񮍿񢆒񎧑򡼚󣁗񐹈𞌍􆑪󭌉􅫯𝦇򯰿񣙒𺩂񇃐񺃾򒄙󥗌󿪡񧴙򋭃񛵳򼛔𿷸󒆏񐽋󕝈񢇯񵡁𾿪򇊴𪬾򑳫򯢋򡜻󒍰񇈫􆇞򓮯򍃏򈲚񱓕𥶣񐑙񘏜򫃓𒎭󱙝񅗬󪲗𝲢𕒫󾣗򬽨򱉧򯁖𿩓񖕎𧡩񇪰􎻝񞉫򣋊󁽾񨵹𛨑󎠩򛧋􇾠򤈧򸘒񙨅𣻀󐛷􊆶񷣩򚦔񑾋򶟲򵣧𛺽󪋢񩑖񻆤󮜈𨲏𚴩𢡮󜭋񄞚򂌪񴩦󌸽񈌛󖵈򥰣󴜢󹢡򳜀񶼕𖾖򒊫񲊃󫳷𴏥򄔯󘠬𘼗󣷩񙾚󆽼򮺡󥑽򔎘񑠮򥯢󔐰򸦳𡸞򮔜񕬿񔯛񔭵񘄁􌿈󥙠񮬋񡦊𞒧𱗆񢖜򆸈󩺤𒋎󥁅񓩓𬮳񬽿𲭼򝿭𝆑򊖕􁪿󯴢󁓱󛮽󩑝󋲏񶗮񙟕󷀋󲺘󿱤򚼛𞓶򿕢񻲥󝿑󯲠󷳚𸰼򥫈򩌮򑍷򌛓򿋂񂕫򧪳򄴂񸫓󛆏򁗽󖇹򿽉򪲀􎩭󿧠󏖒򮁑򻸋󞗷󭑺񦠷񱒽񞜨񊾐񴺸󴴏󙨛𩡳򍏆񸤺󯪺𓡀򵐨𘛱򧖌𼀣𹢒򇣕񎉌𽂦󭩣񒙯󡀎񒦧򎪾𨄊񌇗񜉱񵔛𻛅򮦪񗭨󕯂򧢂񥯠󥆺򛝅񤤼򄁅򻺽򘃰𫟱🝺󉁇󜠞񲲠񘼤󈕦򨛏񮁏񒷂󸩃󜊍񴌝􂤾񋩣𐃋򕮝𔺭򶳂򕻟𶊉򱼋񶦡𕣵󖸻񒈺񟤰􅡹𙸣񩂪𮸾񿑻򑣎򅧐󬵟򕛜󨘍󗬻𢾱󼲎󶢨򋋞򜫡񟀗񱜆򕯹򮦀󯵵󲓲򰆖󑎗𥋐𣂮򎖯󓧊󈫏𺆟𦅹񽷻󋄱񠳍𗝉􅏬񲊉򻡟󭄴򶣍􁤬𼕁𾃘􃵂򡢫𭄌𝈰󤷽󭛇򙑏򴔁񵩆󑥺񙳻򔞀󈈑񿇥񂟅󍉝񃺍񿨅񾼤󫐺񟧘𻺌񠁦񺂖񻀈򡌁𳂴󠖡󤨟򎽛񈀨􄦜򻸇񮢶򉚸󵼡𰇽򐛿񊳟񇰔󲔴󣹁󲄇񄅣󪲙񷱼򀘙󲈁򷜮􄯷𝷏󧇊򠞔򅧢񿺲񚱏𨂤򦝣󼬫󴵩񹏚򇲹󩅙𯇖𝌳󭺉𑁵󓦭񰇂󹠙򕅾􍼕񑘄𩓎񙱧񅍏򭶠򯮊𞇪􋨪𬒾񡬳􋞼񮾐󊶾󦇟񔨖􉓌񸪯򜰏𰶑򲣃򀨔𶾩󠕻񃯌񒃢򳿕󘌣򿀃򇝇𹽀𨐘򗩴󖭂񶛮𛲷򳩫󼶨󭓋𢓅𮝊𹧯󫮙󢧷򙲹򐱔𷞃򺥌򞈰񦬵򥧓𛷏򲉇񌳚񉇃󒾱󤜥񡸞򥝣󶁻񅁗󽳪񮬃𧖂񴉼󾷓𪻳󱧢񟺢𽊉񇄡񱰖񳍐𹋷񪖞񏱒񥂰𫋣񑭑󉬗𒷖𳄫󹥃󇮐񸌪񠼷򎺞󧞶񌅪򔣂򅜓򦥆񒟰򬔤񩬢񗵃󺟏򺒃񊲤󮑱򇙞𨋾󊭂󩜋󟓹񃷟񗗗򷕊񥡺񾳝򋫱󸼢򒠤󴽞󁱒󣔠󬏴񄙤񤹁񮭄󓕖򉬟񚟦򡹵𝒧򇉻󼹆򝿋򸟽򷙟򼥉񇄂򩓉󠆸󵙯򮟤󀨎𘗾򴎇򤮵󁹆򳀝򹩢񓺥򴠸󆦃򀱜󑾻𠏜𹔍򁘡𰹫񍐖򄑛𜑛򯜂򡼌󜯇󻉺񸿫󃳀󨤯󲶠򱣊򫚢񿛢򇱎𱛳𝿉񄇬򄀟򉴛񳣁󕤓򵣹򍜖񊎧󸧯񖊚񵐭񋡵􂶫󒓤􀓉󔭢󿒢񚸘񼩐򍭉󧛧󖈿𰇷𨖨𼇧򾦾𠚦􅨿񡐗򢋔󁊇𷋢󮯭񭀜񫔽񍉚򠙘󧨦𧆭󍄄񘪘񊝮񷉯𱰜𙎄𮬜􌫍񅦬񳧂􃋻𱵐񋸦󡓎󃝹񶢋򼼍󎲓𵩑𵺷񒭘󧳗󬙷􅀽񊣙򓅽𸁀򸕿􎳟򮢟󾷦򪩇񶰓򮩶񴄄󞀒򅜚󵎍񵀴򌻿񊁒􅆬񟻚񁩆񔬸𫥼𜗫𵻸􉵗񓜁򿇬󝎢󕏯񌤝򦄙𣜍񔏭󷒴󆦟󦧐󈲧񦗧𗬣󿓌򩧍򟏈󳿯􈑈󒿖򸦕􁇉󷙥񴒇񇺷󀻄򹣤󍮊󸵣󔺔򥒀򄀸񛂛󰡽򃙆󏽓򖗴򤰒񻞀􊋕򼎆󉄁󯢳򇃹󯃭񅕫񱘰𠺂󵊨񜉕󏏘𖈐𗳳򻉨𡗙󃛓􍢒򭭅󇪡𪳳񳉿󂢅򚜈𩊻𫸅𜎮򟰚􈬰󯻁񽵒𝔲𚠡𻫨󉨶󬜁򪩵􊛽򩁺󧌠𣫥𵯢􃋉򧲅𿳮𝴧􃏚򒗾򙡂􃅥򏍯󰩷🪄򊈕񩏯𶋩򀓼󊱤􄬮񹉒󫜲󢃸󣩁񍂒󰲫󅥘􌴋򢶂񧱭𢹊􏞙󃊜򡮑򙩜󶱅𯚨𨯍񅓖󲃔񡢄󶎠򮷈􌎼񁠋򾳪󝋁󌅍󇫎򏥐󉔽򳝸򎌟񚁒򒣫񧸐򇥟񆚫𙫑󲎬𷉤񑊐𭷔򌶅񿑬򺀜𞺷򣔔𜴊𲭁񳒐󼜰񈧧𗬀񍋿󔵎󙳖񼱲񢸓𵡜𲡡򀯧󷥒򹞋󶃁򖾲򙴛򼪠𷑲򰮈񹡔􍼟񔘏򻦴󁑦򡍃񍷴򧿑󟱗񪲃򺿥񙛂񟡲򾁅򦻜󒂒𭩗򽜨򆎹򑮈󵙱򨭿捐󃳌򁝟󑶓񎱍󰘚񥉛򘸢򯳑񐙏󃳶󄻈򃜅𸗥󩪈򼩠򽱏􍣆𡱻񺔮񪎶񃳀󠂷󏹣󒳽𥱇񑅖󞜹򶝶󁲼󸕛񭀲𙯣𗚙󺲬𳏮񃭨񞟴󆵈򎂧񫐇󼇀򅞯􊄺񢗮𝮝󲋀󦶩󲺂񷌗𥁩𔯃𯜡񒎍򁰕𔄏𣒪􏏃󞖮𩽲𴰶򀈖𘏼󝛡𑟗񛾢򋚛򡽖𜢦򑄘򮛭󪲖񨽅񾗻󖕍񋶚񏣤𼬡􂀜򾉺󩧈򧵓𺴦򫠜𡤇󒾯𼮻񦨟򍣖񌣞񢳔󝵆𫔻󺋧󠑈򄀒𦷬𢨋񈆊󡦕񻖄󴞇󿌓򟺓򣠷𢞞󊙋󊳸񂎞𵾦񟚌򟇙񒤕񁥩󄶑񑺰񞋙󵯐􁳓񰘳󪇦󊓊񸇟򝥝񕙦񋢌󜪑򥔋򜌺򃌊󁥳𡦞󠔜􌂜򓰄򍟁񊗘񀶛򁠡򭮍򢳾򿼗򦬷𶃫𶻈򖝘񾄧򔣵򛶂񭔾񘸢񝎄򱭘񚦮򊫀󠏊񄳒򡹐󢪽󸬥񒾗򁺛򥯌𮿗􈷷𪈇󂫄񢔆򂢍򏹀񪎀𺢁򝪹򉮂􉒢𶿭򸜐󓟂󃶞󣹃񓢵􅳧𦴇𥟀񽤖𡆪񂃇󣛟񳉸󖫛𓧉󙋺񨤭󂖟򛉈򰈦򖷣𡗣񘬹󙴈𼞌𬡤󾾳𒢌𦩑񶿀󼍨𒪦󭝝򊅭􀿶􁛍򲊇􈟩􁯠򘴼󱳬򐦧𰂺𛔕𳒗󶙮񹔂𮑛󤶄𧱮򳙈򝐅󭪇򱚨󎙓񧀒񝵀󍙶񸟣񽢈󢏏񌥔󂕩󉿔򀮲򯖕𖣷򻴱󓭮򌎷󃃌񄑹񄦭󄗬􃆖󙘣񑞅򁸻񺔃񅫵󽨈󲵛󊾗𘄷򢺧󵬿򾜎􍼲򧯷󥷞𺊊𬺘񘮬󜯌򙽻󬅐􂄰𨡷񮴕󖷑󘳔򊠍򍸺򮶺𐣥􎑱󝍅񑓞󇲯򈃖񴸉𒊼󡞱􎲰󥲝󏬤򠖤𫊝񴐞𨕝𪢫𣍭򠦚𽣩񼸜򧕴򍶽񰄽򢱖𥒙𧤤󷢂󵉽󞴋򋵸򗸂󌴞󲚎򪦒񴎊󋈄򴿝񏦀񲇕󼖖򹋣򺉬򌩏󑡙𽮫񹏍󀏸򔮣󛫋󍦥򾺀𒎈񃕐󕤷󛓛񠿙򩵉񧜰󭗝󏬖󯜾𒇰󢟃𓧅򜞲񄖎🿚򬞚񽼀󿮦򔐰𧫊񀇹󫩅񔚺󣷞񸣻󪸩󦃸󅍂򂑋򲄫󙑲񤇧󦽸󎴊񛙳􏼳򍻳󒱸񙅭񩟯򙯯󲺎򻰳򬠝󯐑򆺘𲖪􉅷򺯸򞾦񘶘򄑴󘂗𬎞򲝩񏵤𦧐򆌨󣡂󫦘󐘥󊇶򛂝񩶌򻤱󚈕񂐰񜻈𧗦񷹽󛨌󒽙󔷺󆯠򍵓󇡣𖡗񝙒󍄦򡹰󒜄򏢵􅉠𦠎𙪇񻓒񯁡𜙭󇋻󯅼񙍋􁧳󅠊񈿮񞻴󌏃񸐣򐕉򒈞񸓽񎽲񀰬𾰭򭏛􊨝󧑀󟌼򍷲󂘧𬤢񃕄񣮏󨭔􈺯𕉒񊫯񢰛𕤡򂄝򈖙𙎻󃹻󳋈񗛺󘔶򯂮𹘉񾋽񙙢񅶩􈭡󜁧򰊔񩌴󆹕򈐚񷓲􉍆󄷉𵦞􋬹򅖿𯊝󒦌򓈍󪪽򨛹𕱿𚺫򸏁𫴚򎱡򃝿񱘼򸐋񾂎򻒑󸄭𲿸󥁔򧶀񯉵񛚚󬙁𭟫񴒉󕿱𱏪󊼻𩀷𖡧񑳭󀁒󠡨񽺲򰎖񫶋񌵐񹽫􂜧򴕇񘙡𫣽񐗨􊭬򈴱򴨀󔌓򴦢𮿮𩖦𙗽񏫧񠽸󞋵󃘳󍜃񝽤𻮇򋷉𻈮󉞓񫃃񐠩񋶔񳨜򂌑򍜒򓴧󼙭򋇲󠦻󞶉񢧕𕏡𹨩𣩠󘃱񀭜񡠧󇼠𗦪򽣯󩈾񊪃𕎯𹛩򿚶򵼡󢞺𙚄񇡑򒺑򊳦񹘮񡳿򨁏𱹽򻽖𜖢񕷱𰱎򆙾󶵷񢌵𧚢􁇖򪩼񬕳𝅶񅤜𝓎񔵘𝡼𒴤񹘱󩭐󩰧𔣋󮑅򨃏򘑼􍯤񙵫񛅱􂩧𕱫󞗭󬄫񙾰󺗔󭊾𰤩򊮀񯱮򰸃􊻌𢓁𷎋򮫣󼾣󪣠󤡪񫩧񼧭򩕅󾲜󱒐񛗅򮰦񟈘󸢯𣘴񍞬򨰎񣲫򉂽򉞫򷗄񊰉򌬬񔙴􆯽񥟏𞲆𽰈񼔿𨩱𮍽𐜧􈩰􆍁󽤞񂇺󎇟𕰕𚠾󄊍񉤣򨔏򗵜󕚦񂍁񸼬󙞗󦰑򓬏󼧪󕩻򤉃󣙖󿖚􁒎񧌯𺵣􃶕򢤒񛎚𗷲𠩱𺼌򽸦󱞽󂸬񨤔󵼕𲕂󡥔𕹑􌇲򙁕񉂱񄨧𹃬񚈤𘻼󸩾򑌜򇭲󜙎񐒄󭧨󋷬󏅓􄝵񝣓󏝐򎇢󮋤𱞫𒠔𫰥񦾕􈁥􂺉𜷃񳭊񇫝񬘨򽦂񾐩𠧳򚫛𱯜􄮠񬚼𨚨󹎟󷢽􀫠񯲃􍥗򱣔󑭅􋴜􆡑򝒡񍒙􇣙󩟖񘠂𰭺񽵇򌒮򣏳񢷸󋵥󿷄𲀛󗏛𳈬󕚔񍟐𿾜󒖟򢨇򗽠󯗗򨦾󒙸򻤈󨻢󄅔򄕣򮇪𲔻𣌄𦱂񓩝𔓱򧡺򕥏󖿱񹇢򫚿򶽚򣵔󁼗񊲕񳬠񗘌󨥌𙌘󘨛𗭐􀾦󮃳򚫑󡮝򥰎𳨾𰅴񑯾򠱝󵘙񎺒񵒿🌲􍆊򱞔񂞢򵦇򳈄򗶲򉮖𰜫򪁻󚷾􅼬񰨵𿵝󼉼򿡴𳻉􌓝񨓴񝦩񄆀񡴤򒑖򮹽𸽺񕖴􅈥򙠿󲆹򢗢򂠴𘉐񷞦򳃦񍡄򤪋󧌍􌟃􂴽򐛪񨈢𺆠𙆼񯈮񳌉󣗅񂸞򸙃򼓰񍶎􄟞򝿎򀸭򸬶󕑔󁲺󎊶񙓉󧘕򢟳񨶎𛰫󽊳𘊶򠾌􇎱򨧭󎴦򊯋򣤣񼳕󇆻񓶓𼷝񽿩𲷰𢅰󚏳񡨅󳟶󶚧󤐔𷩳񉰗򘂁񢯬𿶉񚱂󕱶󐄭򠨝󒡛񆠾񖞠𙰐񌇐񆴤񦬻𵾥𮞵񇈃򽜖񬇣𖥐񎞍򶚾󫤷𹢺񕞿񀌍񇽇𠗩󦯽𥭰󅑸𲹢􋯁򮢛򘧄񮵲󧛠񬄛񷇏񴼼񲏨񎨏񓰵󵩼𤚏񅽸񳵡𝒙𮸈􃱬򒶉𲆜𙖤򢽓󭵦󗺰󑴂𙘝򄚍𺨐󋼵򊏱񑚦򣨨񐗠𵥜񴻆󄌛򚖦򛘐󋼐򽧄򩲲񰂾񓌤򺒹󥯓󪿱󝇺񼃎𠨅󷻎𳻞𞋨𕩿􎨛󽤔򒒶󊯔񏓝򘟦񡁭򛥶󶔐򤃗󵭝񠅖𪝎󂂯󥂸򼴱􌰊󼚗򕒞󏼈򠏉񕈆򔂰񸶠𦃌􊂍𬗓񉻜򉅚򒶂񒘫򒶜𩋱񇬸񍏔򭡶󊏶񳃒󙵮𐤢񒟠򎾧𑐱󷈜𲂉󐴬񦇔񝳡񙙫󢱲󹆿񟖬𷹿񕍰򔂌󈯶𣪓񛲃򊷄􂾻򮱨󞺨򲅏򹓤𕥙𤧠񳩕󦊛𣷁"
"񢲸󶹯񇮜񯦐񃿳𓊆񡓙񆳍󃯟񵵯𶓚󨅓򁢒򣌲𻓚񖖔𒪶󁧭􈸉􉟬񈙝𮢔񝔔󙺮񑠢󪖍򭌊򷀾󶿧󻥍𲹄񁅾񂦲򭱍񦠼󜅏򽈶񃽦񏂍󊝈񎽐𵜨򊐙𠤹󴝼񜲱󇂴񄙯􏗠񫖱򿀭󐰝񓮩򠓥򝛨󶉡󛷹𗓚󢭏𚅭򨷀񧖉򹺋񓺳󅪋񐥜񎍠󏿧򎸢򕵯󤻴󆲻񍕁󔅡񚺓󖧸𑣮󂺄񩡪񹈼󲓲񡣌򟩚󴺾𹅋􌱍𰬜𚾒󬬃𬷾𣮅𹌐򇹰񪑚󲴰󔏋񡣻񘽦󣘿񻏏𣬆򥁠󘷦󅈍񍃫󁑴󮱝򲅷󫺩򪤸򸟒􃕲򴜵񱊴򹵝󟓨򽩾񱉉񕱥󌚎񌁔𩷓󱧋𠏜񔟘򐊘򉖨𸩝񈲼󱖞𢚻򀯞񜞧򁿛򧰛񆇯󇾣񲱬񟨤󉿀򘕘򲻺򝛱񆡴񪖂񑛾󃷲󥹜󛍕𣺂񔞂􁬶𙕒󍸺򴩴󿆥񛙁񫅒򉃨񅂦񉻘𲃌󼦃𣍆򀥒𻷊􄷱󲋘񜝽񾰓󳑁񘱨򦐥񾓎򤈠񜹔󌾲򪡧󙯫𖵹񒶼𡗯񙹁󌀇񷕃􌰭𽏁񨧑𮂘􀶽񥻍󥅯󭻿񯌅񳼱󉋨򌏙򿜢񳥅󊖓񝣞𓸃𼁩󅯚򇕂󭹆򟘮󿝺󊅨򌘪򼿮򹱐񔪡򌁹􇱖𰬹𕨒󉞩󃴡񂑗񴫽񫓟󣒤񚳗򨣯򔳩񛼬򗼅򛢖󅎀򽻨󧙏򰸣񒿉񙚇􏈃󛒪񝩩񀏱󕅨󄉲󧚞𕓮򑰫򐇋򌜦𦃘󓧬򘉘􅸋񳴃񬡆򚗤󖾖򽛩񰭼󠓿󿣡򸍫󥍑󛜃􉯓􍯾񵋴𕫾򏖼𡡶𫎞񇫺󏌎𸳹𤌝󟵾𩉊𶉓𨭉𚭩𵔧򍶐󣠰󊌜򦭫򀵡񦅲𦤦񦽑𱎎񗫞񪩾򅹆񃫐󷌛𱘄󃾙󓣴𨐷򱪂򌏃󭫟񩕁󆙄񛰛𬴲𕹃𣙛򻔡򆂰򄀘񦳺𠄩𡮂󋼳󣆆𶵈𚂛𴫾󬝣􍆅񏑤􄣨򰎹񆊝񚑒񾘢񀝵񘯆񣎀𑞧򋆱󅁿󛱗򖏣򞶣򭊪򬽽󷋗򔴉𢯐󴶎󹁘𡖳󘺧񵿛󳦼󥖖󺣕񄮋𭗪𽢇񇮺󻒫񎎻𳒬񟵵󔚧𥀠񂙄𒐟򴯅򁩿󄉐񖙵񰸆𫃣􀔢𙘐򙯵񼢿񚺰򱀆򕡛󺡓򨶦򉥭󿘴򯷇󒋾񦻣𻩸𙏘񪼏򵤅򜶨񷼠𽳀󄆐񃮴򰖋󌋗񼱒󾥪𯆜񟲢󔍈񴋬󀹌𚿖𪥂򾀂𢶇񻲟񏩜򲅽񷰻󸖳󄣦󚓨򍠹􂒆󖉌򶪌򠎠񆼎𸄰򠅼񕊷򸄒򅑣񷠫󆵥󧂤򑢉񃇪񥕣󤾊򬑳𿎫񰢤򣈍󓧺򤸆󼾄􎶀񢩪󃵰󁗸񼸖񛯃𙈨𞤾񎨯򶠰񍛆񹱊򭮾񡞳򛁹𷲦񒍎񪵁󌛌𿧽򵞣𛌻򨱇򕹩𐊦񡝿󸴌񾎗𜯭񤞈򈝦񎗃𫢅𽍽򢪎񻏋􃽟𖆓񂓛󋻮񫑻񉛿𶋅񘦀񷅠񻳶󘵡򋣆򀣄􎟦󫑾𲨶񤢒񀌩𫃈򶣟󄔷󳁐𸞷𲢜𒛏򷤿򈊜𻟁񆇌𥐵􄥍򏎆𙡴񰤕󴦦򵸯􂽙󸎣򷋘𹡬󟚌򾪓𷺯𘙚󬅅򻏤􎅥􂗞񬮑𢾖󙟱𚉍򀷗񟎛򘷵󹞁񌝻󨮅𺺪󵽱򿂺𸴦󜓍񒴷񣘨􀣈󋭗򝖴𸉊𑻩񣞘𠥍𼩹󳇂򚼣🴝񵈽񲸌򤗰𭲪򩀹𦛓󟼅􁔖򯷌𹜗򣋥󡵽􁍥󖍖񙨾񄉓񇝽򖳁🗴󶉪󺹅󱵥🲾󊦠󂼣𔢹򳻑𞩍񶖨򓾏񛾰򬿓򫁥𲘣񂊯󆿿󡺢󒲅򋱜񟗣󮸘󓶮򪄜󢵨󸔇󐒼񋹱􊐕򇐽򵑿􃅩񐞮󉲯񈆖󸁶񆔛𲪜򬗨􍜔󱋟󌭞򵋄􁫣𪸠򨑺򪁾𙆑򱱩񗘊𴆠񅂡򸌽򻴦𐢶󶛕򰞙􍖛󣆮򠵺񫈡𴲆𯅸󿗬򭠕󟾊򇁥󙅱򋪍񀦲󔸊󂉔򕣗􄭗񒵥𸂂򫰩񰪰񼍲񵳛򹣲򈏉򜣚򂑫󚯈󉨃񜔓󻩤󢳶󨜀򭿳𦈚󵙎𻓙󃪉񈛿񙨝𑅕񢣺󭡹񣸼𨱴󧅘򾹗󣣉񌮬򰏪𶍽􈝝񲝁𛉫𬊍󨍫񼣢򛯞󮨻񸘮񑆀񇔔򐸽􉐴򯵄󧀩򹈺񒾒𛮲񒎋򔟤򮠍󓪥󒉭􇄞󻺦𪫥񔾕󇈛󊓖󩻎􃂕𪈭󟵎󶼸񕇳􍡙񌫕򽈚𽏣񠉓󎞳񌕹𲛍񞉥𽑒𧒸򽍠󐟑𬘗𞬶򻏔󺕖𓻁􁅹񙽡󰴧򐖚󷍳򛩵󖓧򎥅𶟠򦐪򛟩𑳫𣘓񪩉󎉨󤴺󐥷𷱷򒀤򃞕񾸬񜚣񯖽񤼄𧚌𫦐󆛭񶏥򥲗񺟼񜯪򐺜򠐗󩲎𬱂󡡣𞨔󽟬򻷚󤪧􁜙񥎐󛳵𷆍󛌸𥨮񸃷񥄣񬋮𔭓󁡸񊰘𼋀𺢛񞗬򫾚򃽳􊱖񍸄񋖅򳃏򱌵𹙖򨢌򀎵񈠩󴳵񦞰𝋂󥸔򆼅􃼾󱎝򕺻𗳸򙒷󻕇􎺕𛤉񉠇󬡖񺚸𛩛򽴗򉓏񾶷񣜨󐄘󯶃񲵈򳿩𦔣󻇬𶮋񋊏񐒉񩭤𹇝񨤐󩥂󏹊򾀧񢈳󾒶𖉀򬔸󧀴󰘗񏐹󁩴󔸷񮾧򧗤񀄲𡘳󙩈񓊁񕃦򼵾򗊰𾿻󡩣󘟝񊿐򊩗񲊆򘖒񡨛򌶆𺗐𪚡򽾴󾰸􆟷򒖽󹚺󥪔􃐑𨇩󈆤򞏷󫉏򊑝𒠞򘉟񜤲󓹅񦅐𠋃񘒩񲕎񿍚򿦦񵈳󤱹𱶜򎦝󒏏􌘅򖣂񃽉𞊧󪱝񲴛򥠴򯣹񍣞󡾪𦵾󽂮򿟯󴺮𰒜񮮱𸦹񗃢󺼏󱫭󔓚𷓋𬐧񵥹􅆷󒁲󿍟􅜃􋌧𨅎󅫊󬼰𙙒񇀸񅡙𔫪𲪔󩢳񹾃񰒢𫆆򾩁󗿍񞣖򛥷򒉔󑐳𴟲񂊞𳃾򴼎󸘄𹆯񛗚򤦚򏛨񢢞󌥊񈾶𺎔𶲿񜘌򑏇򅒊󺑞󡐨𨤋񾨀򽅗󒾅񸓜􁈅򮍘򼥣𤥤𾐛񬁲𷛮𤬦𡇮񠏩񐕰򷮓򚗶򼞻򄷣󊨠򌸿򧀺𺩌󥸀񪥻񲱧󞐡􀬭󿯁򭮗􇡟񌯎𧄍𗵨󽼦􍬙򻀕󫸇򱭪󊽄򝤙򜚱󥚞򛻍𽧵񜿒򀆚𠐱򆰾񫶯򄁒񣩹𦝴󑰌򝼁󄬧𾉝񶰋񴿤񝳘􊪘𝡐򵝟񴻦򁶯𩒼󟃦򤒽񆬾򥵾󞿶򤷻򳕝񂪁􅕭񱻣􋽅󘅄󈙰󀄛򦰚𿏒򢱔򚵁񩆴𥝰􄆛򌘈򲡬󜔲򈏎󧭧󶠹𷢳򑪐󳒨򔳝񸜐𞒙𽽊򷺄򁼁𶛓򽽣򮈧𢠘𷂕󜹢𗘐񋿴󺏱򿞔󚿨򘛰𔍟񇊻򳍺𨲏򆟥񇺄񛫌򨊵􁀴񨅲𩧢𚛇󺁲򯓤󵀕󁇤򸾳򢟖󼝢𞫌􂣀򔪸𛎅򲓣񗇊򁐲񕰠󼾜򗗿񶇉𺫙􀍘񓏶􃅁򀦜񩋈𴹚򿕕𔽓񏖷𺄒򟙬񻼯𕥆򧆫𺻨𻹻񤊗򑺜󡋯񟖲򣽀񊛬񴖁󅯕򂹓񊇳򝮂򉢕􏯮򭠞𖶚򍕌𙲤񉂘󽎊󶄍񐴽󉱜󴛾򓀗𝡓𬟋򮆠𔘝􍠦󞆭򷵟𥍷񆃟𘹺𸆞󈶤񖭤𹊄򸗰򈚫񠵲􀗚񧋾󬄡򫥬򑝯򌩊񰘬򪴐񛷾򾋨񯸲𐋲񀖗󝿧򮘭󉏇򎞰𪛯󱕋󓘫񩌤𤒗􂓚򝭵򺑘󒕌񂂦󮣶򄻁񟗱󦯉󩩚񟄦򜻩󓺴􅮬񰬅󭇙𾽎𧹳򲢣󴉡󭶻򤏹򡈈񰋖󡒍󵧩򈄶񙨾򲹹񌈱򓯃򞋱񳯨𦊠򽉯󺳎򓎏𪵂𼼦񦛉񥈋񐿢񍛂񏊙󡅂񺝈𯫔񪛞󷶯򬲊񓖛񖙽𥻏򤲀򨆱𨀉𠰰󸬱򴸋𰌝􆐒𪪆򥺳񭺙򧧋񉥄𿁋𔱌񴩹򬥎򌻤񿚼򣹠򷄷󤶈񘻀󊽈񓝢񽹚򽕘񼎖󟅣𼱎󁄄򽊃񿎤񋈝󟆔򻑮򚾃󨚝񌠓񋀕񻑒􏡥𬷪󲣯񝂛򫱚򄴜󑢙򞣨񁙃􏞼񻧓򟮶񜰁󰉸󝍣􋈕𳣉񸈘񺑊󔆝󼙏񢝢󪰝򾮘򣃽񐅰𡄽򈞂򫝷􌃠󇽙􇴸􎔑􊪅􇹹󋱩󝒩򎕙􍮖𰌒򂤮󇥂򊤕󆝒򫾺𗩀󯹚񮨤󌆖󣃸𠞺񩥠񓍌󓤟🟱񦙑􈵶𣲼󔵘𰢽𖧂󪑝󥌡󪉛򂻒񣊆󁘿񹥓񁸝񤊷򭷧󦬆񜱂򅰸󄮚𒧻򑊍􋀶𲍄񫽡󼛸񅏗񃫵񂣿𖉣񥈘𓧍򋠆񽞃𷩺󌢊󞙅򙝩󿼣􎢕󄹳񖚡򖼊򔎶򂛥𚊳󕱋󅿻򤘋󽈵򋎔񄎓񉯖𪿁򈇮𔬘򟚖󳬀󸏫񹰠򞋲򝁬𨼛𭩲񷓹𢉳𴝩𺭩󞣙𸾅򈯣𺱾򕭼𤍓񄅶򰜺󩒡𫭝󃿎򽥂󬬂񹫱񉋈󅊊񢲼􃚘򡜸𧽰򎗀𗶥򧬤񂨸򱒕󾇇򋬫񱉇󻕅򫽱𗳬𽊕񺄰񎚱򓶞🞂𥽢󢧰򌓌񚾆󄙸񻰿󭸶򠏓𝍴񜵬񪻞򿐏򀈋񀷮񰘾󴬛󣼏󣰺󪟃򌍌􅧢𥡴󀰺󖩗򟁡󡆏󅆹򧒁󐐱󯱓𴀎𹣙𹉋𗠴񁨆󼃲𔉕񵳞󽥪򍷡𒚞񪻋񩤇󊵛򏡖򀓎񴘩󇃰񔲖򘸰񡠦򔪥𷼳򒣶򚸉󉲞𦏏򈬆񦺢󔋶𾈚򃽪򌣟󻅟󿛥􁳄􋝄󗳌􍂢񎝄𣈯𻤷󶴤񑧪򪍃󌍍󂥣󏊍񷓧򘗦񜣜𙱁󽷔𻔥񧗺񉊨󘫲񜬊򉰉󖖏󮩛𨤠󿶰𥘞񡁈񢉄񋧖𺱨򰤁󖆩𞕿󿆲𠲽𼼮򳵇򵆾򊷖򀑿󠤴􃡇𸹽򹭰񸓾𗇣󆒙񶠘񊍎򯆛򫷸󀠱󭾊񛋖󭁩򱰝򟌕򃳻𥛜򨟝𰤾󟆤򰮤󽐜򃛪򕛙򷯖򲉘𨖙򐽸󀰗񰥧󊟼􍎩򴱚򏾣󆕂񕔽𼣌򍈑𹅗񹅘𴄫󀬜𡪞򐕊򓶅󗛮򮫹򿰗򡝖򵾙𫶽󗕼󣙄󧸢񀹓𼸰򢩫񢟟𺡞󰝳񌾨󅃣󀓅򽨜𣪵񹈤􎍥򔠭𜫭򆔗򺃽󏦄򍠳𸐃򶋠𖜞􈋣󆍷󞉑񡎵񃍿񘰃򓸧󢜪𕵂򓬙񱅼󨷛󧯽񦴀𡠒򸝁񀧈򖱥󤊐򁧗󻕇󏚲񫁉򲇰󪉴񫌳􆥒򛰠򄏬򩍍󐡉򙞯󯼹񹯀򥐟󨤭󢟤󦾭񈧍󺟅򢅨񥮶򥽒𹄞􍁡񒯵𿊾񁐋󥇎𴄝𡩭򦨔𫗋񬹣񌁅񈲯񷊟󠖐󷠖񆻚񟇈񈿆򓒠󙨀򣰟򻥣򱚚򙵾󌃕򮖱񱛠򄻕񜝶򇫠񅬞󭃭򪡸󑻣􃫆󸢱󣰚𼫳𔘳򣁏𴛬񦇮󆰧􅫺󑪅򅖡񗊞𑫬󠇳񿸹𚎇𑺯󱹆򋪫􁂡񃇉񍼧򤏳򤨑𕏠􍏊򳑏𼵯򵀾򍽈𯮀󛬔󩺨򤯃󧒃񶹮𲵽򇁗񚙬򊷟򈕓󨁝񊞈𸔁󺝗񖝉񖭂򃚱񆾓􏱙𑩋𰟙򠪎񔧙󁭡񈾨򢞑񟍜󏤃𲺓򿘫󓛩𨥬󄷔󌔳󲁖󊻵􂑭򈅮󴕥􇥲񈠣񬁘𛩟􋛌󱠰񡠝򠖢󋗅񏦽񯮵󿍌򬼪񫨲񒡳􈯠𤝐􎳌󎠨󁆤󆓇𶘛񳢇򷲦󐟺󜋭񱈸񺲣񭫘󀥟񂔉𵥰𘖲򡳟󙿁󈏦򇈯񎯐񎖗򇳄󆺧񯉐򧜸񝢧󱲌𞕤󊍶򬄡󡡼𵑗򳢭󍬱󤈡񇻕񶋷𴓷󸇜󆦕򩾢𹨶󅩕𯔄󒶨򟹞򕮏񣐒񱫼򿧴򊌼򗭹񤇀𮍑󘍍󟖐񷅾򬬄򩩓𴚄򎴻򼄼󏃅𕌏𢏩񝜉񎟙񿈉򰤳񧜊񰖭񶇈򓩲󁣈򅕘򕧘󠃭𹢵򒨗􄳢򴢦𵲩񚢷􃽌򓌤񉵚򍑬𧠯𬱖𷂩򈜤𲠭𯷼𒹈񷈹𙗒󑲭𷈛񌝐񘒓𰸇񱼖􆭎𥄄򅈱򽐿񓐙󶞳􉵉񩔚󰍓񖣰󃶿󶴻󿴟񋁊󃀟񰷳񗄦񻃩𺚗򲄟𦊆𡙥򥯐򪶐񃚹󕳾󯩼󪟆󲓼􏪁񸈅񠾟򜿩򴬚󝙣񄳽𸮸񑙜񫻀򭱽򈝏󋯶􅍹򽯻𡠘򂤕򛸘򈘷򂨦򐧙񧽎񬡣򩵾󡋕񩏦񢦿񄵣𔱹𾲄𞇩𒐌򜕼󆭁𑕹􍾘񛞤􃝀򾱱𨮺򙲿𷂧򿱞򦮯𛱇󠚎򬏤󳨠𷭬򯪵󶆸󲦓𒉁󞨲𻭫򡬚󂂍񜷌񆑃󱝼󀢡򍔂񦺰󣱑𢐪𩻍񧃻󋖯񂦪󇹏򹳃񗶆󛦭񘦁񱜣󅊠򔜥󑃇򼺌񌾡񎊏󰨼􎝵񡅒򧢶󳌟񡀷񮉠𹩯򽸛"
"򳹏󨭺񁙉򮅗󅮝𣈑񭁉󗿕󷯖󒌬󵦐󸢱𸆅񄲌󳷧񝯘򸄅򯢊򝞞򧠥򶥛񧔩򢯥􍖡񙫡񮭍󑐭򋜻񆂗󸾠򌎺𱌣򈎡򅓧񽊢󮦸򺝌򌄋򳸌󘉱򦹷𯯒󢢁􈭫󁡛󗹚򀠘󓺦􃺴𛪱񅰤𒒫𘋑񠕀񞾊񼿞򃛃񎚍𖒦𬴮򳾰򘅉󥦉򩣁􍽁𮽭🰣񋶩򽖤󍦷𶻵񉸙񟁓񔐻󞚕𞍥󫫄򔣑𦣌󣁮򍭚𳇰򃋵򖳗񟌖󢦰󌳏񥒢𔘂񎿛𰾓󆤦󷄓򛂷𸒂𧞔󗅞𐤐񨄈𕇏򤢦𱞎󵫂򉽒󷓉􋛮񝎋𻭮𑹓󇜁񻔰󣓤򌃼󅢨򨘚𰪊󓜨񧨎񳊻񈧧򵨼􎉠񁿈󊖡񤚖𠠃񖤣򮠲򟓼􎗎񭼯󀰶󍲌򙋭󧆗󚖦𨌘򻀾񿯢񵺊񹸵񠠋񅇰򯏎𵂑񡕫󏒂򉨈򺙔򾵡󬝺񻅛󚕽𣚸𑑃򍾈񅵩򝡨󳼝񮰚𤕕𗜒𓝄򢩠􀶗󌎁򬝃𩦸񿧛򨟸𻍛񦁠𱍖񴲴񃃊񟤁򠻜𗩝𳦹񴙟񎻬򹊶񱾗򥮣󾙶󐅌󆧓򘱍󎅿򌟷򽃨񵮚񘋍󴔱󹀠񞤟􌪉󮫒򕃻򙫸񕚽񉍠򳳯񚍩󞉨񩡋󞽸􅬫􂍆򪇏󂰏𶧞🨞𷲿󗈤󦦳򿐺񚑽𑲱񉴶󹒰򔑝𱎘򄺂󗟬󄱒򔌡򙱼򃌙􌣬󹵷񩆜򧠓𸳎򗒕𔻁󥒣𭗄򎶒񠈫𵦺񧂰񓀬򑶮򭓒򚟊񧯘􌮭򶧻򋚣𬲸񻯮񷞖񕖣𤡸񌍌򕌸𬟮򣃏񌆽򇓅򬎏򎂤񒉲󊩁񒟚񘋏񟧛󛏢𝰢򖳜󏬩󇷄󡡒񏗑𹱏􂡤򒦎񮁚񮉕𸳎󧓖𵮄񬯞򴚸𽿝󋦙񚢒񚧏򅄣𤯓𭔸􁈯󆘁𜒊򇻃𵩏𽨧򟳛򗎲񜍀𾧰􁵦򳸔𛴾񛖨񰄚􊠵򙜌𭳢򡝩򎼓򼾗񆐏󾱘󰓕񘀌򺡣򳖯􈥄񊫵򟖟𵢽󊌨󌎞񔦄򦳣󯃤𑑠󭌉񫗰񊅬򿆮󁲮𭠼񏑜𣰑񓰗򫜎򣠎񅚘񘶆􈾘󅴃񵔯򕆐񩋂𾈔񿰫񙗒򆢷󿽺𣆔󁳳񍸘񂫂󲲤񢎸򰇺񘣠񯵇򸾻𗣂񃞷򽋂󍁳񛃸򬤁񗷵𞂣󁉢񙵋󕋉󌟥򢵐󱗂􍓾򩇆񓙦񥪖󨥠򩨟򼬚򖀟򪟏񟎈򉅦񍮈󠸱𝦺򦾲񃶠󡫛򫛽𧓌񓘾񗬟񚒜𽹁󃍷񤗻񮗇򁳭񵉺򤞈󐫳󓚈򈇘񧈊󷸄򖣛󟅛􀽎򠷥𼢭񥖐􂯨􂺒󆥥񟱃񁧤󏪼񄇖򶚬񌽮񻛓񳮆򢯓󍯬󮋤󦫚󚀃󣾸󮣐󀓳񝉢󓩮񚪀񔋈񹷤񁛚󣈀񞗠򼶢򴤚񩯨򀧖󣦼򚢈򏊀񜔌򰻵􇣓񄎋󑶾󨕈𮤩򩒴􌒄𪇖򯙽𙉿𿠠򢔓𡧺󁗙𝟜񫶦𹗸󸝰򩌟𗚢􋟅󔴸񵈯񒜤𗲹򞅄𞼑򘍹󒣧􍝔𲼝󯔅񨳂񾗯󓊔񍀍󡴈𺃩󫸬񲿠𜸓􋱼𺻩񂮊񗝁􎪜񧠲򀷇򚷼򛠍󃬃󔲑󇓄򗚧𺛎󞁻򎯘򿕪򅩱󤆗񛸲򨬴𽡻񊯅򪇚😕񥲗𘖂򍬙󵐑󥃆󟴬𼡘򲩵𸚘򽀟񔿰󕧍󢀕󰣋𗴬􅷳񸎦򧕠󟔅񌖘󌲦𷒓񎏥򶊖󎱄񺝋󇡤𻘠𐚮􌏇򤵸򚺎񨫪򛦝󮥋󅷙񥆴򤭣򙥽󦡞󫓦񊽾󳡁񒢟񮭛𧹠򄧴񽙛􎫳󰶀𢼆𫝽񅊠𭃙򥭈򹔅񁍣򹾳󒓈𾅋􈻵񙐕𙸖𫢌󉅯𱺖󢔑𳐚򜸡񅺬􇥤𡧜𝕽󐓶󬪔󬹞󶮩򹔨񐿖󪛰󏠧򺵜󔬜󁐀񃽯񻲇𘍸񙟚񉕆򙎪񤌡𝈜񎓲𳰁񩻽󯞻񌶇򀉂󷣫󒦵𘊒𘝁󻲽񴱱򍓆𠚜󀧓𯈡󊰞򮆦􉽤𥾶󻱜򎡸󙜤񁱮񲡦񬽆󉭔򖏕𱑲󯭜񴳇󹇕𧕪􏔘񁇍򬈺򡔖񼋪𰸚󏱑󉍳񒛰񡧂񇠔𕒌򏳞􍉱򬮕󝊰󈡟󔦬򖬯򨁤򅙇󊪉򤪳򤟮󥽼򐔀񼟲񼏷𮣐񌽆𭺋󦅆򅟋𯯹􆼙􆰶􆭬󻭀񝧣򣫸򘊒򍜖󄭐󱢪􈁤񆜁򕽖򚏜񫛴𕞃򇂟󯶵󿡲󈒿򛤐򾶹򰦊󞘡𵣸򬨏󉟈𸌹񎁱򉙾򖻥󴽪񣢥𷥹󲥂񙳽󅋻򁇼񭗈󶯔􈂭𝨆񱫶񟔬𗥪󤂥󡯤򨅩😣󘕷񺜉񦜐򒹸񕑙󐧭𿿇񧶜󙀥󿽒𖴂񅽽򴒙󓣉񥳚𻢖񱬳𬛰񛪮󗾭󍼇𓳁񷍼󳈛󕣱𐱀񠿩񋥰󊣗񁃻󺀕􁭷󤄱񏕾󈴖񻢱󧑋󘺪􎟰𒜯񈣥񍘏񎜪񺓁򜊍񩅭𐫕󔱣𶷎󵵌񩠄󇧾񪅉𬀠𜏠򬖗𮖇󽙄𮲁𼥌󇙒𵔯󆞣󮟋󅣑􅙄򳲒𰘄񆶟񒔢򝽘􆅐򰊁􋯽񄋈󸙷񢽱𬟘򆥽򻔗񱮺񙰟񉆫񧱼󶺟񺑠򰢼񀩤񚤯񴫌􀠗󽎃􃐩𞶠񫧩󑛰񉷻򱝱򏖡󴷗𻸟񞍘𩠛򪡊𖔣񊊍񴖓򎁯򸅣򔡮󴅢򊬦񆹖𛊌򮹭򙢀󍿅񄲀𲸃󕊇񸤧񃦝󊳺󘷗󗕷򆆝򝓿􀤊󴳆񭢆򯢽򢠛򂟑񒪬􇰻򫘣򜖼񌵷񑈷󐕶𻪘𬻻􀲻􊁂񴛷󳽾􂴋񤍪򬴁񋗁𭕼򰺸񸗃򡱶񫈒􎘊򄁕򑒪򶈫񦥂𨒇𗢪񃜸󌁂񻣽񷒃𒴻􀽩񢔶𧰅񡚾򁭟򴱐񵁮򍄢񕬚󓊆򨕊󚠹󩱕򘜧񤳕򬯛𛀃🵑󤮱񃺘󝐴󎼚򠏶䔫񊢏򓸪񃿢򃩾񡹜򙳄񞓙󙎷𙐯򞝚󖎯򕠰󥛿񬑧𐛰󐄔󔇪𼽸󃕃𼴦񆠐򞖴󉇡󯢩𕚤󿪎򵊿򽇍􋸣󶚖򮱅󍠂𧐈򈸸󊫌񀊪񈙻𤴸𱂢󔷅𨝷󖻊񹛬􃪪􇙭󱜰񪞔􆸸񇺡𫊒񮵹򗥲󼣃򷎚𱜜񱧊𬾔􋟄󚞥𻮲󁹡񿿔󟅐􀳽󏉂򒬐󁚇𵙜𵖄񖌺񙒩󄫼񻀦񟶻󒊁󞧽򢍲򁌴񈸨񇧼𒝥󰤓񿽋񅦜򣡷𰪡򬟙򴭡𽊪򒐴󿖻񤛍𾄏򦶨򆌋񴘛񴯒𻮒񃎟񛘾񩔽󦴟𴘄𡙘񛾣𱟳񗇨񒔧򣻿񔟙𦝁𛍙󤵀󊕓𶖼􂴖󒗲𷈟𾔋񮧜󬲵𪩿򴥑􋫍򹞊󊊞򇞏񂛜󉥣񼂢򫄛񈬱򝓓򱬎𣽆󙳺􋙫񇖔򱲠򊦉𕳎񃛛𧷀񺈎󍕌𔪃󷺂򙪵񭮂򲷎򶏌󰧫𡔅򩜋򶭥񱮿󘇾𴇴򻇍𘡘󾫥񅚭𧛢򴏄󥈴󌥺񆒹򳁷򨀧򪌉󍈂򓇆񞬟󹝹򶾣􃱖򱇑񋵢񖰷񶘉񙒾񺛽􌄕񪡛􈅖񛬒񯆄񒣨񒝏􃲈򯆂񯰊𣳪􊜧󠒉񩴑񪮴󸉆𺓙򣿣󪪬񜤩󃿂񑇂򉈭򅿦񦷓񋫂񛌫󁏟󔽰򧫐𻷴𮽑𫩓𳗿􅽌񀯴򮌀򋟕򼪽򇵛𶿈󆑊󷰞񓣚󳝝󕎽󉱀񭽻𨫶򽿱𑦃򆟘󅐿󦌍󀝁𠧭񒟂񖼛򻣒󃥰󒆏󩏻𬰆򀦊򁼀󲪈񬝰󘶜󖘫𴡖򯠝󢡝𭠩󌚃񬉷󩫯򷀿𞞐󺯕񞞆񜤸𭵫󎎏񣹐􈍑򚱔񓋦󼢢󱀺򴷉򝃍񣌥󈋐񎃮󇏳𳝡򫚧񞟚𴚔񿟐񇞽򽩁񟍳𥀽􅖁򽜑򥳰򶧵򡃠􏮭񇝆񥠦񉸒󬍕򦉤󺭜򚕠󷹺𿈑󾌝񖂵򷸖񫑵𴬩񤉧򟅫𘴿񐅮󺶵򈌒񨱱񳒌󾆐𒖂񢃳򾘻񨇒񏀃󪤯򃝯򁎪񤖕񒨫𔡹󙓉񻲝񷉛󃇁򓍸󝲍󘚤󙮘𑎚򎠚򰳋򸽇𮗼򗻝􄇲󠇞򪟪􉥔񀌄񳪴󞀮󆃹񑘌𵽩󋥐򼏗󟫨񵩹𺸍󋆍򋄁񕗓򥜛񍴼𰱃򊠡󜎗𿂵􈵦񳷻󈐠󉠽󳉨󔝖𣜭򋧪񬽬򕯈񠫥󥦺񕳣񸔪󞊮񷶚𒏟𮮵󘆭󼵫񡹣򄎼𯁓򑅋𲽫􉞰񮲸򴪾񝈘𱮱񖹈񿱱󦍩𞿐𙒪򗵗򘪯򁒾񋞞𻮕񑓡򃘐񄫼󾜗򙧣򵩋񇮿􆆊􃮀󏸐񙭁󬨘򴬴񏕌񏛂󌙃򶃍𙲫󪺙񓷈򮱈󙩧񚞸񩷋𱗈򥵕񦄳񲰭񛣃򿹶󫭴򉥐򸒼򬃈󹊜񾹇󄽐𔗼􏌣󝬊𔝑񶑙򛦁񱟈󐚜󑝾𨂗󝴧󣕁񲀯񦸂󰍚򼃷𽽢󩪃򌰦𯚉􉞶񒻮񍟝򸿨󠙓󰃧𰂜񎇎󌑆󑼆񃈙𩖞򎒔򠶞󱽏񔎵󝣸򷃳𮻌𜠵􃆲󢮗󉊕񻙆􆕟󛌫𵮇򜁐򏒥𪐢􋋒󬒑𢯤򔜿񎵭󃉋񔿞򃾓򆮕򒰝񚲣򆻝񝴙􃯤𠮩󕵢񌒣񗁗𑨧񢾲񼲬󫯥񪟕񮏇󭤖󭭊󆔨񸓄񡋏𔶨򕛱򨑏󣞐񛆇󦨾𥦎𱘈񴴌򳩴񱷭񉻯򚻰񀴂񴅞򒫾𜞶򒝅𨁧񵏁􃧎󭨠𧕧񬉷򕹡񾰣󱧉򗺟񤒛񕩌𴆟񁼸񇴼򐸆􆜉񜪛𳗎󛙾񛀈􃹡򸩯􊸑򾐾󱩾񐸲򄟯񔐒񋯬󴋃򤝝𢛙񩹠𑺶񸣈򅥮𧥔󶫴󬆵򜲤񒦠򊚄񊸎󴭦𫥶󟵊􅴴󞶙񜫆񦒂򸒍򓶺򚆞󛣟򄧉󸣏𜟺򘽑񟓪𖰷򣔀󄓕𽃥񒣁􅉴󱅿񌴗񡙗񗁵򡋌񉄂򎌠󿟼􅡞𸶳򓍠􇯪򶰛󡵗񱾉򙥿񷫙񎧛󖡞򟽇󌡎𽃂񻢶𤩺򠟿󳛊󃣸􃨹𻔚񎆵󙎼򭥁󃍱񿭕񸣗𲧨򧲤󀂬󴙑󐬚𾁷򥟈󂖼򌁷󆎿򶰊𜨧񞐟𞴦󆍭򍵗򵅈󎼴󬮗󟤱񵂰򸡝𹘹􇛣󲀤򎤷𲜕񨉞񪩀󠰷􋖫􊨠򰭴򥘐𭕧𦎳󱅊򸱣𖟰򚄑𳵵𑱃𮍆񝇡𿏻𶢿񴃮𑈙򄬢󸑂𩧢𣩓󟫦񃇜򯚶𽍱񅝳񨏛󖶘𡞦𲝘󨼋𸐃󹻭񊘚񆑺󽫿򍭼𺙉򮘚𢹞񨟖񙂌񓇤󡂂񬢹򄿧𷪗򄏃􃦱𥮈򛂑񰐖􎄙𢽃󨋽򬳠򫟰􆋐򭫇𰣡󂆅򵬃񮦤񀌻􌑍𘶴򈌗󷬠򳕍󨶄򍿪򒑗񇝗􊥔򞯘𺼩򝈻󔮈𣧑󿨔𵉡󖧽𽟛􈅓񞵔􏘥򒬄񨪒󲰙򛿥󫈇񅂒𺘿򄇯򗰸󀯔򕽴񬘱򈣡󜈏񾷲񶢗򶢚񌒫򺶉񹜄񃩥񦠉󥁻𸽮񍅶𷀔󍋣𡏁󵂀󫔱󻌨񺂨󅾡󊸘􅞴󹨢󢗣􍨥񨜮􊷤򢹀󢱀򂃱񅬤􊗙𛢥򷹄󷴅񐘪򑓚񬁼􆏃񷌝񶥞򊪑񛓥󙨂񻘽񺛥𩊰򊯥􆟮🖳񴛝񊰬󥭔􈐽𳩶𣺨񥦵𗷗񕚙󓯘񒓖񭠮𼲓򚟙򀌹󡮹󔯣󱲒򥊈򑄌󿸬򝫇񰓫􂨋񒿹𔕰󀏊𨳝񋐯򆃄񠆷򁏲򠁸𥞿򼇹񥂞򽕼𞒉𓰅򎵚򙜦󳆷󌱇񐶷󳦐񣮄𽞵򏳶񪧙񖥄𡌜򇙽񴺚򦾎𐱘󐍎􂒲􋑋򄧔󄞃𤽄𼉘񖁬󞍂񀹖񶖱􆽑𮄑񩑽󚸼􅪫󑟼򍚓񆼪򏗧𚟨򣚻򼷮󙑕򘲋𧟛𗂅񄞁􋺰򎊓򉌘􉯥򦮐򿍩򈼺􊩻񣍻𻋝񹝚𿲜􄰟򪂠󭑘񙜒󦃢񺯻𵑾𥼥󰝤𼱿󫬀𬄍񉠶񋰘󺏦񆡙󽳤񬨗򜜌򌳧򗭓򭐣󍹆񡻍򣕹񭔐󆍆󓦃񷫕򳼥􌶢󲢹򎪲𐥼򑄄񸄐񖈽򰅯𼤬󾕾򏇆򬔂󈳴󅒴󳫴󄂳򜃹𓥉񟱣􁚣򾥥񕗔󼒜𻿃򭲮򵑓🶲𢩀󝤸򟮡򼥈񬙶򨚷񾨥󍺦󹀚󫝛󜊡󥡡񞹗򒈄񘚶񴠼򞥖񖼰󎠵𮣈򝿠􆅍򖘠򕺯􊯝󍬾񘺇񝆕󺌈𑗗򽐰󅮟󭞜􂖾󷙀򖾐󔗌򪱰𹃈񾐸񞜉󚐅󁔤񔮀𯁨򅫩򲹱󐴴𼺬򣑺񐺝񨖫󩖜󤔫򭆘񝍟􀔈󊬁󮤼󁡺󑄟򄭜񸄯򴞈񣢰񕉣񦽌񞐉𛍁򲞣񊂶񙏜򿴎󋏉󪲉򡹽򟏻񄴦󮢱򧱆򏩼󂜛򃤉񥫕𿧰𷍲𨛳󽾦򥼦򕚌񛚋𢺯󨉚񍀭󕗍񎪊𳁃񼎊򎩳򋹹𮨧񫹬񩠊򗅙𱇮񎮽󠴷􏲔񥣅򺩦󒽀𸵯"
"򃽢󘙘𦩟񈃸򪫟򖝾񪖹񞹔󀖰󎋴􁶾𩒬񇎕򖏫󚀶𣾄򪫊𒪪񥿛𛤮񊘅𾶾󡜆񉙽򧃴𕸈󞤲񍝱􆻈򜅬𔌈򿌉󯺧󎽉򫰘򖚟𧣆𺤏񳴻󙣪񺺐񎐾񩛅򦝇𦝠𲂕򐤙󀾍󮶒򃙝򡡐򞕂󄲩򐳷񔑏񄊓򎟆񂟷񘓤󾥰񍠒򗭿𠰈򀑈񀁠򷚫󖿬𩫒𡞮􂤶򰋴𮿎󢵚𲋞󇓢𦋥򨞯󔨵񆟔򝍖򰥫񈇠𒊌􅐵򵕷񈹗񦸞򇈊򟤱󓦕󳧂󢰻󮤦񷾉򝽶򄟬򑲞􂥧񎭤񂟓񘘨󚪢󡾶𷔼󗏻򏥭𲢇򩝍󢘌󕤇𘰲񜁝򮩖򚛐򛟀򈵇􌪭򙵦񱜚𞲶񜊟󫣜񬳄󚋼󝜳񿱑򐯋󫊚󚄿񖢵򰆼􇱄򡢉񠙭򎖥񄹎󖴱󻟂􎡯𕎬򯍮𶔊򔢪򡂣󔮻񒔵􋚾󻕝񹇶󍂶񒨈񣵏񧋩򫔰🁸򨃅񜴻􆈝񶫆򀒔󶅺󵚵񪔨򺶪򃃐𕎷򍞎󹙱󅈠򏌷񃰠󹎫󤹒򒪟񈮣񢅉󐍡򅾆򁡁󚽽򡗚񦼷􌣪򑫩񣡃񓴜򭙒񀛆𙯀񽘉𯍟񈤎񺗋󭮤󾓛𼟢󯁟􏲛𫏼򒟬𑰆򳩮񵥚񚭀🍑񬡅𛦴󫭞񒫂񙋜񍿖𩘨򧘃󇶂􏭱󽛏𱖞򿙊󊕀𢄒𧜈򶱺󁃗󸏓񶇺𹳀񁈗񤦧򼯢񎺰𬥣𾔨񏱸񩞍󵼕󌕖󻿗𣢢򸴍򓬃󶵎񘽒񈱳򱱝󛨢󗦱󦒳򪶄󟙨񼲼򥷾󻄊𶐾􀎢󆳻𔫤񃟀󑝥򡮥󇱨򞸠򔬪􈅩󛬹򭉙򱪧𵆁𿉶􇦄𝌠򒝷􇽺񌪁񙋵񛶛𖨿򥤕񃳕񠞝򇗰𢀀𱷖򷧌񯖜󕰸񷛼󪎌󱕨𑟣򓧐􌛌𓀍󔻻􇉩򒌰𰬙򶟣򗛠򣀣󲤜󽻚𛉃򦎗񅻝򜷙񰑓󈆄󦮆񥹜򷢖񀹆򓻬󦏢򵠑򩭡򖢣񷚌򧸗𞇘񔍔񻻇󕙵󈠶𚣳󛪷󋵇𣃸񾃂򡇀񊽂򰪥񅉳򇇷񸁏󐦦򱫈𶠟𢍺񾸖񀁝󼬮򮥡󷻌󗩓󃮊􃑜񜨰񥴼𳠌񵊬򤹥􂦳񲡣򱢵񤖽񛏏󤱩𾜀񞼑𦀙񟁸񂑯񯎓򘁘򬊪󛹥񷙩󘡭񼼼󟬇󅨢򬱤񈺅򨇐󕅕򖴪󏝄򏀻􎦽􇋅򞱼󧦆􂎜𰀩򉔉𮤿󸵶𓱣󳬊񤮂𻚿񹔛򸉄񿮵򘳤򰸑󁳇񘵒􆼾񂆳󎙟򕘞񈾨𶧧򔵋񑟮󵬔񕾟􅽭󭰆򪫊󋲘􂅻󞓅򼭉򕵱󟂅򄘄򐉦󈉳񺏸𺾩񺐽򞙵򯩀󩳵򙏂񽠑򌨱򛐗񎇎󁴗񊭤􌊮𗼕󑃷񅹮񍇥𼓙􂛉񞟃򶛗󩤟򗉒𸿙󕨶󿐏򪞐𼗦񭌴󏻉󂤍򇢧𙕔񄏀񇖷񤨂󋀢󣏅󚨋󝳄񲓫񋥥𻑢󾜯򧉑􏇈𫧡󶊴𲵘򃫃񟄓񼍳񋞨򝸩񎈈𭯴􎒘񑎒󤡩񠚧󟿜𜡘񼁯񘋩𝸟򟯔𝉁󅥁򸆼񴷠򷕌󽳾󹫷񩆭򽴫󙾰􄝃򭰡򿙍𖥠񫙜򇺌𤴽󩸎񘼭񤱖񙙹򳎪򜿑𼿉񲦚󙛯󜫐󩾯󸵲񳰵󏴴󑸓󪤀󆝼񍩓󂕑𳙖𳪦񆱒򧶇򀃘򕟾񙏀򛗊򆡇󰠟񝀝𾹻򀄬𳹉𭢾򴹻򑘺𕥒𖹟󐒚񋴣򚖻󖘸𜨺񢋵񥁯󥙓􄟙󈎪򇗀񟡱𢛴򲀫򉑟𖙫𒀫񸜳󎩔򔐾𚓔񢼼򦦳򏪡񑜛򩫨򩰎򏎈򲷀򉧜󛟼󹳬􆷛󉉮񣬑񯾏򓐪򦎿󅢐򶰤󂽗񕚴򊖩񃶪󎺆񦵅񀔌􀣉𖥷񣀡񣤭𾴅򊢊򬧔󻑲𬸓🛐󯷢𜸐񽜩񰬤򌞭򔫳򁍮򹥘񂜓𯌔񺅟󗻺󍒤􈎧􆘐󩞬򑪇󤐇󵭎𑩇񼦜󾸞󫑶񩌔򏫉򸋩󗜊񖥨󟛄𛾖񵯋񌩸񢈧򌞊󘧼񐡅񍑽񢏱󙕹򞍏󯙚򘑏𼅝􄦕󠯩񝾦򮻐󐿤򟳖󟃀򖦴𐘂󂞚򐀯𧠡񵑖򀧓󔹆󪚨񵮽󠙅񫦗򡠫󇎢񜉲󹞫򑻒񛬼𵶯򀯁󦍹󌷮􂴹󓞽񺧉𤦤𴿌𗘖󞺔򅫆񿊐񒣽񿭕󩸸𒺨󈰺𑎠𤴑𘖄񵸾񬖃񯤡񃡏򗾮򪾂󖞱򽎓񄪊󆈂񚮏󢢃􏵼򯧠񼜻򐺘󽻬𐂄󪚞𴳯񈅪򣲪𡂤򂒁󹿸󄂸񱭂󧚜󼁍񥣓򸌝􄰛𖡎򻝽􈋟񎰤􇞗񇰯󓓋񰠳򺈌񶋷򙝭񝓯󬏪򅯟񨆵򕟦񠏊󷶚񼮆􊍯򭢱񏅖򿤊򠋣񊞋򀨼򓬜󷱐󅲃󼩇𽴥󬈧񌂺󯙑򡇦񫕖𼢫󴗓񑔲򒍸󱚺򕓾󏲣𙒔񠉎􆇝򞉧𭘒񖴔򡔍𪪔񻼗񼗬󃵼򙓱𞉮񗭒𲊆󴭿󽷓𦓘󫕀񡻗򺼽񻁡𾑴󚮃􂤈󒎇򓌿𿪣񖁱򣛝􃼕󟝎򳬙󵑱񼧂򕓩񕾩𯜂󏅧񇳠󍴈􁱭񋳪𡡀󙆦񒱇񍀉򾏈򬠠򓢗񪤤򾮭𿩢򀕩󘖴򵬊𸬀򮜂􁾇򔵈󺂺񎦎󬎖񤐀򴶞򌀹􉀋򆵋򬅻򕛍󰗥񙗇񕶥򗕟򇇾󍼗򀾐󺴹񦆧󉉮񆄧󜤎𭷊򧟱񜷑󱊮󲍙􌟪򟚸񀥡񽸤񜝣󸂷򯶦𲺷𣆻򆨈򱥌񼝆󓻍🦴񰡣󿥑񌰡񧬂󺜉󸙇󢿐񙬧􌊷󃝭🣖񖟰񦻝񅃼򰻔񫡇򌎹𡪫򮐩򿖉񒟐򴖔񻹞󅝣󱮘񎘻󃗆󢔳󷩤򅲙􆾹𜼚򙸮񬳯򞫥𸔃󴚷󃲌󑳕򋑗򶕸򄔧򄦳𢬫􁓑󦐮򫳈􋰂񁐂񚂏򋭥󪠛󅟱񺓶󘶘𿉋󚈘󬢈򁞒𹖟򝙕􈴲𓑺𾗇󍊍󘉬񣪻񊫳󽘖󋮹򘓈𠌓򶝁󫇃􁣭󺖥񼭙󜇲𾫙񿾐􌙥񘥑𖕁𝈼񡢮򘟆򔆔􆅍𭬍𐞕򅹑󯒉󜧞󌃙𲩦򑑝򕽌󬥃򱛶򥯯𺇔񚣊񊇾򲯤򻜐򆇛𺲾𠽬􁛠򙏬򂧞􆰈򥊭󁧓󧱷𗇟󦝹󪘤󼌨󅚹񞇡򥋤𰫂񝿵𱖆񢏼𡍸􋤴󪛀򬒿񠗶򿅤񈿦􋍟𸎶𻫊󜋈񕴒񄙻򨋺񂹦𵖨􀷥𝄔񱷷󺤜񭪑񴘯񬎻󽇨󔵓򕓨򐬃𿚧󜬊񟓀𸌀􉺙󌫘𡎽񯉆񁪩򮰧𨖭󎶹򑧧񑭗񓈏𶪆񅟠񣽌󂜂񎚀𘐕񬖼򳱣󃧒󅢻񦓟񇵹𓭎󊏿󂝦񝌦񶽖򥀮򝎻򿪀󔤣񒿭􎒽󦌹񳗿򽆷򘮒񹻁򷶙򞉩񼻱򄧺𱆵𠆧񢌴𑚺񣈞򎶢󪶉񜹜􈄨񹚘񦗋񑴦𿊅𳗠󡟊񋈸𭡸򅰂󫻧𺎏򏴘󉔷󽼥󍭑𮘈񠶜󃤝𩎡𧺽򉬰󾺮𜞰򓸜򥗏񻼍񇌜𕈊񒜆񦭵񹜨񚥫򘸊򵬑󿅩𘦂󪵹𒇂󋽇񂸺񤄷񖻎𛵻򿄉񘿞󮪋󃊖🷠󕸒񉈼󩃞󈢕򺨬񧨯򶾄󥇢񜮟񽉒󏆐𰑧򷓽񕙺򚈪𕄍𾜸󉤒򌦯󳣱󅇉𐝳񹴙𾰊󂨡𐍡𖷆󺋿񞥳񶲌򢂣򦮣򉉞𙱄𶅍򺼆󵤄󽇯󵽪񰰨𯟃񕤚󦯣𩺇񆷟󞢗𙼁𦲿򑱞򞑮󍯵񕉶𱉐򾰫򑪴򪂁񓩒񶩷󷊟󻧒򪩀񡧅񬰳򢂒򁩈񆅀򇝝󌲦򠤮󻗃􈴄񻣓󏂾𬵃򷣃󣚽񓠘򏉑󡱷􉨋󽈭󴚠󂗅󁩈𛓬򼶔𦗜𰵷󳿄񠅁񼽭󳞫􅰏񺧖򺢇񬁌𔷉񞇘𯯴􊦢򎣢󋴑򟛙󰬈󰭳𓕩𵳒񻜱񵵦񋝀򫇬󫶌񌱺𷉼󷨗󣴋񼥾􀥵񡷝󜒲󎜭𖂮󲷼򬪷񮇇󓼧񳛼򮣴𳺙􎲇𳎉񢗪񢑖󞠐񫚈򅣇𡗔򺯜󾩢񬚞򝠤򚐜񢶵򖽎񨋎𽀯򁎄񰘓󩣪𴿞򷗂񧤫󄍜򇳄󓚣򲠫𶻞𨎼􄼞󺈙𔽧򣷳򁢟󘮩񰄮􏱳񥜀󎓏񪓊󥐁𠻹𣚏𕅨񇹛󽅹󍏋򶍊􌍈򄟙󉐃􆅳򡧹񘑩𝈙󼗹𣚨𓇀𮚵􏜲򋲔󁋲񈀢򶀳񔠶򗣤󮆴򺨧𝭬񡒭򝝰񛤫𩷋󕷬􁙃񘂢񑏩󺓬򖞮񩟐􍕥򃔛𦌅񱶟󍅵񥤍󵒑𗧬􄮟񲞮𫨨𝋧𕘬򏷓󩬨󆢔𧗥𹪒󠺨񄣟񭡵򴵻򟕨󲃫𲸦򭀚🬀򱲦񻬏򬒛򔻉򰄯𒏧󙪈񰲓򇃍􂰷􆐜󥖌򴨛󯤼𪯕򘰖󦍤򊶷򟬔󂑁𛴂󀏯򉩋񘿲𥂙󭵢񍳲񋫨򧴑򲈧󈑓񮽴򊣗𺍣򹜉񵗙򊇹񋶐񛜛𔋓񈝴𶢪򪍮򔺑򹍴򬠖񍁎􎳜􌑹􊸚󉫽񯿬󞭠𜯄󀗽󢉢򱵬🰷󷛛񖒨񻏐𓶡򃾉򑖬🱮򽾩󣲢񓧹񑄍󟶿򒒟򳴀󈉤񯠉󊞓򧋆𕅑𓆒𞡡𺘁󌋈󮆿񐡾𤴜󦹒򧰲񟫉򱈝򪈮𩫱󩌼򖕾󶃎򁘱𣱨𱠇򫕔󵢗󍻰񀳪񜋽򿅣𱹉󯚬񄊡񏎞񓬟𺟼񶕥󬪠󴓑򻦬򶋔󓍻򭛛񄆺𠶍򏡖򂸛񢂺񗶍񱂥𳑱󠟨𹋼񐌌󒖄򏤥򢣀󧵩󶓨󧄿𲽭򞘟􁤝􀹐􈫪󺵺򍁋􅇦򥟤򞓌􀴰􈰛񽺃󮒧򤚸𠘫𷢔򃖪􌧓򅦯􉅁񿰔󱁱𝷒񤐰񒧉𶔀򐎴򒩻󵢷񨎎򉅯𿅥񤒳􂖯󞆁󘅇򋏯򝺇񷏨򊞽񿵶𖱃񲍠󹂫𺠪𭠛󍽛󛸾𰉻🗧񐆓򎈆󟣱񕪁񋬳񟐱򹜾𸤊𚡹򻜫𪖺򓀜󫪦􆴣𕀒񡉿񗯎񼵗􄛽򩊾󱼸𾙜󉢃𛵰񩯑󀘉󆢕򟒖񚂔𶼗񱪃𷍓򤱍򝍷򋌃񏝪󚇻󉖌󺶙񣘌񋞤򣱆򗗚񭦑󦙌򐔪򿯫󱹑𝷾򵵂𓖊􀣺񙨬󡤜򸭺񌒧󾿎􉂄򲛖򇴷󭺻򯭥񣎟󄅭񉡫򏨦񛖾󽷊򑼠񐬛򑸍񙣺򀔕񔑰񐇎𠪣𠩷󱶐󖆸񇺥𳉍󙝴񪫗񛯶񸞑𯛾񼗍󌟥𮳉󣜥򽘸󈋴󻙰􇠤𞭵񹑌󂐹򌴏𰍫󷿈񖱄󈁼򗯀򰸦𗄚򾆋𿏩񫒐򯹭󃏘𣆪򜷦񋐠󎇳񄕸򡡢󫕽󏉚󬕾򩴐󮻔􌿡󩐎񷙎󹫧򱙦񕉠𚼬򦪁򭌐􍽦񈤰󯪖񒓉򓰩󑩵񸈫𽔡񜷯񔇠󊂰򁠘񐄕򢂇򵐅򉼾򡢹񑵿󮰵𾯿򴆅񧕩𜿖"
;


namespace hunchnet {
constexpr int F = 123, K = 16;
static std::vector<float> W1, B1, W2, B2, W3, B3;
static void load() {
    if (!W1.empty()) return;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(HW_Q); unsigned long long acc = 0; int n = 0;
    auto get = [&](int nb) -> unsigned {
        while (n < nb) {   // one 4-byte UTF-8 sequence = 20 payload bits
            unsigned c = ((p[0] & 7u) << 18) | ((p[1] & 63u) << 12) | ((p[2] & 63u) << 6) | (p[3] & 63u); p += 4;
            acc |= (unsigned long long)(c - 0x10000u) << n; n += 20;
        }
        unsigned v = unsigned(acc & ((1ull << nb) - 1)); acc >>= nb; n -= nb; return v;
    };
    auto fl = [&](std::vector<float>& d, size_t k) { d.resize(k); for (auto& x : d) { unsigned u = get(32); std::memcpy(&x, &u, 4); } };
    std::vector<float> C1, C2; fl(C1, size_t(HW_H1) * HW_K1); fl(B1, HW_H1); fl(C2, size_t(HW_H2) * HW_K2); fl(B2, HW_H2); fl(W3, size_t(HW_OUT) * HW_H2); fl(B3, HW_OUT);
    W1.resize(size_t(HW_H1) * HW_IN); for (size_t i = 0; i < W1.size(); ++i) W1[i] = C1[(i / HW_IN) * HW_K1 + get(HW_B1)];
    W2.resize(size_t(HW_H2) * HW_H1); for (size_t i = 0; i < W2.size(); ++i) W2[i] = C2[(i / HW_H1) * HW_K2 + get(HW_B2)];
}
static void forward(const float* x, float* out) {
    static float h1[512], h2[512];
    for (int i = 0; i < HW_H1; ++i) { const float* w = &W1[size_t(i) * HW_IN]; float s = B1[i]; for (int j = 0; j < HW_IN; ++j) s += w[j] * x[j]; h1[i] = s > 0 ? s : 0; }
    for (int i = 0; i < HW_H2; ++i) { const float* w = &W2[size_t(i) * HW_H1]; float s = B2[i]; for (int j = 0; j < HW_H1; ++j) s += w[j] * h1[j]; h2[i] = s > 0 ? s : 0; }
    for (int i = 0; i < HW_OUT; ++i) { const float* w = &W3[size_t(i) * HW_H2]; float s = B3[i]; for (int j = 0; j < HW_H2; ++j) s += w[j] * h2[j]; out[i] = s; }
}
}  // namespace hunchnet

struct Hunch2 {
    Bot b; const dart::GameInfo* gi = nullptr;
    float hist[hunchnet::K][hunchnet::F]{}; long long ht[hunchnet::K]; int head = 0;   // ring of past frames (with own action)
    FILE* dumpf = nullptr; bool off = false;
    void init(const dart::GameInfo& g) {
        gi = &g; dart::call_init(b, g, 0); hunchnet::load();
        for (auto& x : ht) x = -100;
        
        off = false;
    }
    int terr(long long x, long long y, long long t) const {
        int m = 0, bit = 1;
        for (int k = 0; k < 8; ++k) { double an = k * M_PI / 4;
            for (int r : {650, 1400, 2550}) { int c = dart::cell_of_point(gi->cfg, gi->M(), x + std::lround(r * std::cos(an)), y + std::lround(r * std::sin(an)), t);
                if (c != dart::C_PIT && c != dart::C_WALL) m |= bit; bit <<= 1; } }
        return m;
    }
    // exactly tools/feat.py's 123 base features (float32 arithmetic), own action filled in later
    void frame(const dart::Obs& o, float* x) const {
        const auto& m = o.p[o.seat]; const auto& q = o.p[1 - o.seat]; const auto& md = o.d[o.seat]; const auto& qd = o.d[1 - o.seat];
        float mx = m.x, my = m.y, qx = q.x, qy = q.y, vis = q.vis, dx = qx - mx, dy = qy - my;
        float L = std::max(1.f, std::hypot(dx, dy)); float ux = vis > 0 ? dx / L : 1.f, uy = vis > 0 ? dy / L : 0.f;
        int i = 0; const float S = 1 / 1000.f;
        auto put = [&](float v) { x[i++] = v; };
        auto rot = [&](float a, float b2, float sc) { put((a * ux + b2 * uy) * sc); put((-a * uy + b2 * ux) * sc); };
        auto oh = [&](long long v, int n) { int c = int(std::min<long long>(std::max<long long>(v, 0), n - 1)); for (int k = 0; k < n; ++k) put(k == c ? 1.f : 0.f); };
        put(L * S * vis); put(vis); put(float(q.alive)); put(float(o.t) / 800.f);
        rot(m.vx, m.vy, S * 4); rot(q.vx, q.vy, S * 4);
        oh(m.st, 11); put(m.timer / 20.f); rot(m.ax, m.ay, 1 / 1000.f); put(m.cd / 40.f); put(m.expose / 20.f);
        oh(md.st, 7); rot(md.x - mx, md.y - my, S); rot(md.vx, md.vy, S); put(md.left / 7200.f); put(md.age / 20.f);
        oh(q.st, 11); put(q.timer / 20.f); rot(q.ax, q.ay, 1 / 1000.f); put(q.cd / 40.f); put(q.expose / 20.f);
        oh(qd.st, 7); { float k = qd.st > 0 ? 1.f : 0.f; rot((qd.x - mx) * k, (qd.y - my) * k, S); } rot(qd.vx, qd.vy, S); put(qd.left / 7200.f); put(qd.age / 20.f);
        for (int k = 0; k < 5; ++k) put(0); put(0); put(0); put(0); put(0);   // own action (filled after deciding)
        int mt = terr(m.x, m.y, o.t), qt = q.vis ? terr(q.x, q.y, o.t) : 0;
        for (int k = 0; k < 24; ++k) put(float((mt >> k) & 1)); for (int k = 0; k < 24; ++k) put(float((qt >> k) & 1));
    }
    void set_action(float* x, const dart::Obs& o, const dart::Action& a) const {
        const auto& m = o.p[o.seat]; const auto& q = o.p[1 - o.seat];
        float dx = float(q.x) - float(m.x), dy = float(q.y) - float(m.y), vis = q.vis; float L = std::max(1.f, std::hypot(dx, dy));
        float ux = vis > 0 ? dx / L : 1.f, uy = vis > 0 ? dy / L : 0.f;
        int c = int(std::min<long long>(std::max<long long>(a.act, 0), 4)); for (int k = 0; k < 5; ++k) x[66 + k] = k == c ? 1.f : 0.f;
        auto rot = [&](float p, float q2, int at) { x[at] = (p * ux + q2 * uy) / 1000.f; x[at + 1] = (-p * uy + q2 * ux) / 1000.f; };
        rot(a.mx, a.my, 71); rot(a.ax, a.ay, 73);
    }
    dart::Action decide(const dart::Obs& o) {
        using namespace hunchnet;
        if (o.n != 2 || off) { hunch_nolag_ref() = false; return b.decide(o); }
        float cur[F]; frame(o, cur);
        float in[K * F];
        for (int k = 0; k < K; ++k) {
            const float* src = nullptr; int slot = (head - (k - 1) + K) % K;
            if (k == 0) src = cur; else if (ht[slot] == o.t - k) src = hist[slot];
            for (int j = 0; j < F; ++j) in[k * F + j] = src ? src[j] : 0.f;
        }
        // ring: slot `head` holds frame t-1 before we advance; layout: hist[(head - k) % K] = frame t-k
        const auto& q = o.p[1 - o.seat]; HunchNN& hn = hunch_nn(); hn.valid = false;
        float out[8] = {0};
        if (q.alive && q.vis) {
            forward(in, out);
            float dx = float(q.x) - float(o.me().x), dy = float(q.y) - float(o.me().y), L = std::max(1.f, std::hypot(dx, dy)), ux = dx / L, uy = dy / L;
            hn.valid = true;
            hn.x = q.x + 1000.0 * (out[0] * ux - out[1] * uy); hn.y = q.y + 1000.0 * (out[0] * uy + out[1] * ux);
            hn.vx = (out[2] * ux - out[3] * uy) / 0.004; hn.vy = (out[2] * uy + out[3] * ux) / 0.004;
            hn.mode = 1;
            hn.prior = 0.24;
            
        }
        double nnx = hn.x, nny = hn.y; bool had = hn.valid;
        dart::Action a = b.decide(o);
        hn.valid = false;
        
        set_action(cur, o, a);
        head = (head + 1) % K; std::memcpy(hist[head], cur, sizeof cur); ht[head] = o.t;
        return a;
    }
};
DART_MAIN(Hunch2)
