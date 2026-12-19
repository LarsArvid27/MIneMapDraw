// Seed search engine: matches a painted map against Minecraft worlds in rounds.
// Each round looks at far fewer candidates (a seed at one size) in more detail:
//   1. the strongest noise octaves of the climate that says most about the drawing
//   2. land/ocean, temperature and humidity together
//   3. biomes on a 40 x 40 grid, leaving out the tiniest noise
//   4. exact biomes, then nudging position and size while the match improves
// What a round lets through depends on the score to beat, so the search gets
// stricter, and faster, as better worlds are found.
// Minecraft 1.17 and older has no climate noise, so it goes from a rough layer map to 4.
// Built on cubiomes (MIT, Cubitect and contributors).
#include "generator.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <wasm_simd128.h>
#ifdef __wasm__
#define API(n) __attribute__((export_name(#n)))
#else
#define API(n)
#endif

#define G 80            // drawing grid
#define CG 10           // coarse grid
#define FG 40           // fine grid
#define NCAT 21
#define MAXM 12         // furthest offset, in coarse cells
#define CS (CG+2*MAXM)
#define FS (CS+32)      // row length of coarse bytes, with room for 32-byte reads
#define MX 48           // longest grid side for noise, a multiple of 4
#define MAXW 9          // sizes tried per seed
#define Q 16            // value bins per climate, so a lookup fits one SIMD register
enum {ANY,OCEAN,WARM,FROZEN,LAND,PLAINS,FOREST,DARK,TAIGA,SNOWY,MOUNT,DESERT,SAVANNA,BADLANDS,JUNGLE,SWAMP,MUSH,CHERRY,DAPPLED,RIVER,BEACH};

static uint8_t catOf[256];
static float cred[NCAT][NCAT];
static int MC, modern, W[MAXW]={4096}, nW=1, M=2, order1;
static Generator gen, genL;
static uint8_t target[G*G], act[CG*CG];
static float cw[G*G],                  // how much each drawn cell counts
  Vk[CG*CG][NCAT], Vf[FG*FG][NCAT];
static int *lbuf; static size_t lcap;

typedef struct { uint64_t seed; float s; int ox, oz, k; } Cand; // offset in coarse cells, k = which size
typedef struct { uint32_t lo, hi; int cx, cz; float score, shape, biome; int width; } Res;
static Res res[8];
static uint8_t tbuf[G*G];
static uint8_t ibuf[512*512];
API(targetPtr) uint8_t *targetPtr(void){return tbuf;}
API(resPtr) Res *resPtr(void){return res;}
API(imgPtr) uint8_t *imgPtr(void){return ibuf;}

static void cats(void){
    memset(catOf, LAND, 256);
#define S(c,...) {int a[]={__VA_ARGS__};for(size_t i=0;i<sizeof a/sizeof*a;i++)catOf[a[i]]=c;}
    S(OCEAN,ocean,deep_ocean,cold_ocean,deep_cold_ocean)
    S(WARM,warm_ocean,lukewarm_ocean,deep_lukewarm_ocean,deep_warm_ocean)
    S(FROZEN,frozen_ocean,deep_frozen_ocean)
    S(PLAINS,plains,sunflower_plains,meadow)
    S(FOREST,forest,flower_forest,wooded_hills,birch_forest,birch_forest_hills,tall_birch_forest,tall_birch_hills)
    S(DARK,dark_forest,dark_forest_hills,pale_garden)
    S(TAIGA,taiga,taiga_hills,taiga_mountains,giant_tree_taiga,giant_tree_taiga_hills,giant_spruce_taiga,giant_spruce_taiga_hills)
    S(SNOWY,snowy_tundra,snowy_mountains,ice_spikes,snowy_taiga,snowy_taiga_hills,snowy_taiga_mountains,snowy_beach)
    S(MOUNT,mountains,gravelly_mountains,wooded_mountains,modified_gravelly_mountains,mountain_edge,snowy_slopes,grove,jagged_peaks,frozen_peaks,stony_peaks)
    S(DESERT,desert,desert_hills,desert_lakes)
    S(SAVANNA,savanna,savanna_plateau,shattered_savanna,shattered_savanna_plateau)
    S(BADLANDS,badlands,wooded_badlands_plateau,badlands_plateau,eroded_badlands,modified_wooded_badlands_plateau,modified_badlands_plateau)
    S(JUNGLE,jungle,jungle_hills,jungle_edge,modified_jungle,modified_jungle_edge,bamboo_jungle,bamboo_jungle_hills)
    S(SWAMP,swamp,swamp_hills,mangrove_swamp)
    S(MUSH,mushroom_fields,mushroom_field_shore)
    S(CHERRY,cherry_grove) S(DAPPLED,dappled_forest)
    S(RIVER,river,frozen_river) S(BEACH,beach,stone_shore)
}
static void pair(int a,int b,float v){cred[a][b]=cred[b][a]=v;}
static int isWater(int c){return c>=OCEAN&&c<=FROZEN;}
static void credits(void){
    for(int p=0;p<NCAT;p++)for(int a=0;a<NCAT;a++){
        float v;
        if(p==ANY) v=0;
        else if(isWater(p)) v = isWater(a)?(p==OCEAN||p==a?1:.6f):a==RIVER?.5f:a==BEACH?.3f:0;
        else if(p==LAND) v = isWater(a)?0:a==RIVER?.8f:1;
        else v = isWater(a)?0:a==p?1:a==RIVER||a==BEACH?.45f:.35f;
        cred[p][a]=v;
    }
    pair(PLAINS,FOREST,.5);pair(PLAINS,SAVANNA,.5);pair(PLAINS,CHERRY,.5);pair(FOREST,DARK,.65);
    pair(FOREST,TAIGA,.5);pair(FOREST,JUNGLE,.5);pair(FOREST,DAPPLED,.6);pair(TAIGA,DAPPLED,.55);
    pair(TAIGA,SNOWY,.5);pair(SNOWY,MOUNT,.5);pair(DESERT,BADLANDS,.55);pair(DESERT,SAVANNA,.5);
    pair(SAVANNA,BADLANDS,.5);pair(SWAMP,FOREST,.45);pair(SWAMP,DARK,.45);pair(CHERRY,MOUNT,.5);
}
static uint64_t mix(uint64_t z){z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}
static inline double cpos(int i,int w){return (int)(((i-M+.5)/CG-.5)*w/4);} // coarse column i, in 1:4 units

// ---- fast climate noise (1.18+) -------------------------------------------
// Same results as cubiomes, but a whole grid is sampled at once. Points in the same
// noise cell share its corners, and each line of corners is blended along x only once.
typedef struct {uint8_t d[258]; uint8_t h2; float d2,t2,amp; double a,c,lac;} Oct; // one octave
typedef struct {uint64_t lo,hi; const double*amp; int omin,len; float norm;} Clim;
// temperature, humidity, continentalness (land/ocean), erosion, weirdness
static const double AT[]={1.5,0,1,0,0,0},AH[]={1,1,0,0,0,0},AC[]={1,1,2,2,2,1,1,1,1},AE[]={1,1,0,1,1},AW[]={1,2,1,0,0,0};
// salts are the hashes of the climate names, as in cubiomes
static const Clim CL[5]={
 {0x5c7e6b29735f0d7f,0xf7d86f1bbc734988,AT,-10,6,15./12},{0x81bb4d22e8dc168e,0xf1c8b4bea16303cd,AH,-8,6,10./9},
 {0x83886c9d0ae3a662,0xafa638a61b42e8ad,AC,-9,9,45./30},{0xd02491e6058f6fd8,0x4792512c94c17a80,AE,-9,5,25./18},
 {0xefc8ef4d36102b34,0x1beeeb324a0f24ea,AW,-7,6,15./12}};
static const uint64_t OS[17][2]={{0xc613bf766619f992,0x954753f86691b86a},{0x7eee475a921c6cf5,0xf2bd39426f8da413},{0xfc0027cef9683114,0xb758d3954dcbfdd3},{0xd1fc8a05be565eca,0xdc2a3915cbdda25b},{0xb198de63a8012672,0x7b84cad43ef7b5a8},{0x0fd787bfbc403ec3,0x74a4a31ca21b48b8},{0x36d326eed40efeb2,0x5be9ce18223c636a},{0x082fe255f8be6631,0x4e96119e22dedc81},{0x0ef68ec68504005e,0x48b6bf93a2789640},{0xf11268128982754f,0x257a1d670430b0aa},{0xe51c98ce7d1de664,0x5f9478a733040c45},{0x6d7b49e7e429850a,0x2e3063c622a24777},{0xbd90d5377ba1b762,0xc07317d419a7548d},{0x53d39c6752dac858,0xbcd1c5a80ab65b3e},{0xb4a24d7a84e7677b,0x023ff9668e89b5c4},{0xdffa22b534c5f608,0xb9b67517d3665ca9},{0xd50708086cef4d7c,0x6e1651ecc7f43309}};
static inline void iota256(uint8_t*d){
    v128_t q=wasm_i8x16_const(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),st=wasm_i8x16_splat(16);
    for(int i=0;i<256;i+=16,q=wasm_i8x16_add(q,st))wasm_v128_store(d+i,q);
}
static inline void ostart(Oct*o,Xoroshiro*r,double amp,double lac){
    o->a=xNextDouble(r)*256;double b=xNextDouble(r)*256;o->c=xNextDouble(r)*256;iota256(o->d);
    int h=(int)b;float f=b-h;o->h2=h;o->d2=f;o->t2=f*f*f*(f*(f*6-15)+10);o->amp=amp;o->lac=lac;
}
// Two octaves side by side: each shuffle step waits for the one before, so a pair costs little more than one.
// exact=0 skips the redraw that happens about once in 60,000 shuffles.
static void oinit2(Oct*o,uint64_t l0,uint64_t h0,uint64_t l1,uint64_t h1,double amp,double lac,int exact){
    Xoroshiro r={l0,h0},q={l1,h1};ostart(o,&r,amp,lac);ostart(o+1,&q,amp,lac);
    uint8_t*a=o[0].d,*b=o[1].d;
    if(exact){for(int i=0;i<256;i++){int j=xNextInt(&r,256-i)+i,k=xNextInt(&q,256-i)+i;uint8_t t=a[i],u=b[i];a[i]=a[j];a[j]=t;b[i]=b[k];b[k]=u;}}
    else{l0=r.lo;h0=r.hi;l1=q.lo;h1=q.hi;
#define STEP(l,h,n) uint64_t n;{uint64_t t=l+h;n=((t<<17)|(t>>47))+l;h^=l;l=((l<<49)|(l>>15))^h^(h<<21);h=(h<<28)|(h>>36);}
        for(int i=0;i<256;i++){STEP(l0,h0,n0)STEP(l1,h1,n1)
            int j=((n0&0xffffffffull)*(256-i)>>32)+i,k=((n1&0xffffffffull)*(256-i)>>32)+i;
            uint8_t t=a[i],u=b[i];a[i]=a[j];a[j]=t;b[i]=b[k];b[k]=u;}}
    a[256]=a[0];b[256]=b[0];
}
// perlin directions as {x, z, y}
static const float GV[16][4]={{1,0,1},{-1,0,1},{1,0,-1},{-1,0,-1},{1,1,0},{-1,1,0},{1,-1,0},{-1,-1,0},{0,1,1},{0,1,-1},{0,-1,1},{0,-1,-1},{1,0,1},{0,1,-1},{-1,0,1},{0,-1,-1}};
#define F4(x) wasm_f32x4_splat(x)
#define MUL wasm_f32x4_mul
#define ADD wasm_f32x4_add
// adds one octave over the grid X x Z into out (row length st); nx is a multiple of 4
static void oadd(const Oct*o,const double*X,int nx,const double*Z,int nz,double f,float norm,float*out,int st){
    static v128_t ux[MX/4],tx[MX/4],cor[2*MX],lb[2][MX/4],lc[2][MX/4];static int32_t col[MX];static int l[MX],r[MX];static uint8_t g0[2*MX],g1[2*MX];
    double k=f*o->lac;int n=0,last=-1<<30;const uint8_t*d=o->d;
    const v128_t k2=wasm_f64x2_splat(k),a2=wasm_f64x2_splat(o->a),one=F4(1);
    for(int j=0;j<nx;j+=4){
        v128_t p=wasm_f64x2_add(wasm_f64x2_mul(wasm_v128_load(X+j),k2),a2),q=wasm_f64x2_add(wasm_f64x2_mul(wasm_v128_load(X+j+2),k2),a2);
        v128_t fp=wasm_f64x2_floor(p),fq=wasm_f64x2_floor(q);
        v128_t u=wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(p,fp)),wasm_f32x4_demote_f64x2_zero(wasm_f64x2_sub(q,fq)),0,1,4,5);
        wasm_v128_store(col+j,wasm_i32x4_shuffle(wasm_i32x4_trunc_sat_f64x2_zero(fp),wasm_i32x4_trunc_sat_f64x2_zero(fq),0,1,4,5));
        ux[j/4]=u;tx[j/4]=MUL(MUL(MUL(u,u),u),ADD(MUL(u,wasm_f32x4_sub(MUL(u,F4(6)),F4(15))),F4(10)));}
    for(int j=0;j<nx;j++){int c=col[j];
        for(int e=0;e<2;e++){int cc=c+e,ix;
            if(n&&cc==last)ix=n-1;else if(n>1&&cc==last-1)ix=n-2;
            else{uint8_t h=d[cc&255]+o->h2;g0[n]=d[h];g1[n]=d[h+1];ix=n++;last=cc;}
            if(e)r[j]=ix;else l[j]=ix;}}
    float d2=o->d2,t2=o->t2,am=o->amp*norm;int have[2]={-1<<30,-1<<30};
    v128_t ma=wasm_f32x4_make(1-t2,1-t2,(1-t2)*d2,0),mb=wasm_f32x4_make(t2,t2,t2*(d2-1),0);
    for(int z=0;z<nz;z++){double p=Z[z]*k+o->c,fl=__builtin_floor(p);int c=(int)fl;float v=p-fl,t=v*v*v*(v*(v*6-15)+10);
        for(int e=0;e<2;e++){int s=(c+e)&1;if(have[s]==c+e)continue;have[s]=c+e;uint8_t h3=c+e;
            for(int i=0;i<n;i++)cor[i]=ADD(MUL(wasm_v128_load(GV[d[(uint8_t)(g0[i]+h3)]&15]),ma),MUL(wasm_v128_load(GV[d[(uint8_t)(g1[i]+h3)]&15]),mb));
            for(int j=0;j<nx;j+=4){
                // the corners left and right of four points, turned into x, z and constant parts
#define CORNERS(m,A,B,C) v128_t A,B,C;{v128_t a=cor[m[j]],b=cor[m[j+1]],g=cor[m[j+2]],h=cor[m[j+3]],\
    q=wasm_i32x4_shuffle(a,b,0,4,1,5),w=wasm_i32x4_shuffle(g,h,0,4,1,5);A=wasm_i32x4_shuffle(q,w,0,1,4,5);B=wasm_i32x4_shuffle(q,w,2,3,6,7);\
    C=wasm_i32x4_shuffle(wasm_i32x4_shuffle(a,b,2,6,2,6),wasm_i32x4_shuffle(g,h,2,6,2,6),0,1,4,5);}
                CORNERS(l,A0,B0,C0)CORNERS(r,A1,B1,C1)v128_t u=ux[j/4],t=tx[j/4];
                lb[s][j/4]=ADD(B0,MUL(t,wasm_f32x4_sub(B1,B0)));
                v128_t y0=ADD(MUL(A0,u),C0),y1=ADD(MUL(A1,wasm_f32x4_sub(u,one)),C1);lc[s][j/4]=ADD(y0,MUL(t,wasm_f32x4_sub(y1,y0)));}}
        int s0=c&1,s1=s0^1;v128_t k0=F4(am*(1-t)*v),k1=F4(am*(1-t)),k2=F4(am*t*(v-1)),k3=F4(am*t);float*w=out+z*st;
        for(int j=0;j<nx;j+=4)wasm_v128_store(w+j,ADD(wasm_v128_load(w+j),ADD(ADD(MUL(lb[s0][j/4],k0),MUL(lc[s0][j/4],k1)),ADD(MUL(lb[s1][j/4],k2),MUL(lc[s1][j/4],k3)))));
    }
}
typedef struct{uint64_t al,ah,bl,bh;}Roots;
static Roots cseed(uint64_t xlo,uint64_t xhi,int np){Xoroshiro r={xlo^CL[np].lo,xhi^CL[np].hi};Roots c;c.al=xNextLong(&r);c.ah=xNextLong(&r);c.bl=xNextLong(&r);c.bh=xNextLong(&r);return c;}
// octave pair p (counting only non-zero ones) of one climate; returns 0 when there is none
static int pairOf(const Roots*c,int np,int p,Oct o[2],int exact){
    const Clim*q=&CL[np];double per=(double)(1<<(q->len-1))/((1<<q->len)-1);
    for(int i=0;i<q->len;i++){if(q->amp[i]==0||p--)continue;
        const uint64_t*m=OS[16+q->omin+i];
        oinit2(o,c->al^m[0],c->ah^m[1],c->bl^m[0],c->bh^m[1],q->amp[i]*per/(1<<i),1./(1<<-(q->omin+i)),exact);return 1;}
    return 0;
}
static inline void padd(const Oct*o,int np,const double*X,int nx,const double*Z,int nz,float*out,int st){
    oadd(o,X,nx,Z,nz,1,CL[np].norm,out,st);oadd(o+1,X,nx,Z,nz,337./331,CL[np].norm,out,st);}
static void cadd(const Roots*c,int np,int k0,int k1,const double*X,int nx,const double*Z,int nz,float*out,int st,int exact){
    Oct o[2];for(int p=k0;p<k1&&pairOf(c,np,p,o,exact);p++)padd(o,np,X,nx,Z,nz,out,st);}
static void rootsOf(uint64_t s,uint64_t*lo,uint64_t*hi){Xoroshiro r;xSetSeed(&r,s);*lo=xNextLong(&r);*hi=xNextLong(&r);}

// ---- biomes from a table ---------------------------------------------------
// Between these boundaries (every one used by any version) the surface biome cannot change,
// so each box is looked up in cubiomes once and remembered.
static const int16_t BT[]={-10000,-8000,-4500,-1500,0,2000,5500,10000},BH[]={-12000,-10500,-10000,-3500,-1000,0,1000,3000,7000,10000},
 BC[]={-12000,-10500,-10000,-4550,-1900,-1100,0,300,3000,5500,8000,10000},BE[]={-12000,-10500,-10000,-7799,-3750,-2225,0,500,4500,5500,10000},
 BW[]={-12000,-11000,-10500,-10000,-9333,-8500,-7666,-5666,-4000,-2666,-500,0,500,2666,4000,5000,5666,7666,9333,10000,11000};
static const struct{const int16_t*b;int n;}BB[5]={{BT,8},{BH,10},{BC,12},{BE,11},{BW,21}};
static uint8_t box[9*11*13*12*22];
// categories over a grid of positions in 1:4 units; pairs = how many octave pairs of each climate to use
static void biomesAt(uint64_t s,const double*X,int nx,const double*Z,int nz,uint8_t*out,int st,int exact){
    static float v[5][MX*MX];static int16_t q[5][MX*MX];static uint32_t ix[MX*MX];static uint8_t eq[MX*MX+8];
    static const int few[5]={2,2,5,3,3};
    double P[MX];int n4=(nx+3)&~3,n=n4*nz;for(int i=0;i<n4;i++)P[i]=X[i<nx?i:nx-1];
    uint64_t lo,hi;rootsOf(s,&lo,&hi);memset(ix,0,n*sizeof*ix);memset(eq,0,n);
    for(int c=0;c<5;c++){memset(v[c],0,n*sizeof(float));Roots r=cseed(lo,hi,c);cadd(&r,c,0,exact?9:few[c],P,n4,Z,nz,v[c],n4,exact);
        for(int i=0;i<n;i+=4){v128_t a=wasm_i32x4_trunc_sat_f32x4(MUL(wasm_v128_load(v[c]+i),F4(1e4f)));
            a=wasm_i16x8_narrow_i32x4(a,a);wasm_v128_store64_lane(q[c]+i,a,0);
            v128_t b=wasm_i16x8_splat(0),e=b;for(int k=0;k<BB[c].n;k++){v128_t t=wasm_i16x8_splat(BB[c].b[k]);b=wasm_i16x8_sub(b,wasm_i16x8_gt(a,t));e=wasm_v128_or(e,wasm_i16x8_eq(a,t));}
            wasm_v128_store(ix+i,wasm_i32x4_add(wasm_i32x4_mul(wasm_v128_load(ix+i),wasm_i32x4_splat(BB[c].n+1)),wasm_u32x4_extend_low_u16x8(b)));
            uint32_t m;wasm_v128_store32_lane(&m,wasm_i8x16_narrow_i16x8(e,e),0);if(m)*(uint32_t*)(eq+i)|=m;}}
    for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){int i=z*n4+x;uint8_t c=box[ix[i]];
        if(!c||eq[i]){int64_t p[6]={q[0][i],q[1][i],q[2][i],q[3][i],0,q[4][i]};
            // a point exactly on a boundary is not remembered
            c=catOf[climateToBiome(MC,(uint64_t*)p,NULL)&255];if(!eq[i])box[ix[i]]=c;}
        out[z*st+x]=c;}
}

// ---- learning what climates turn into --------------------------------------
#define NS 75000
static float sv[3][2][NS];              // land/ocean, temperature, humidity: first octave pair, pairs of round 2
static uint8_t sc[NS];
static const int NPOF[3]={2,0,1}, PAIRS[3]={3,2,2};
static float lo0[3][2],sc0[3][2];       // bins: (value - lo) * scale
static float mar[3][2][Q][NCAT];        // expected match per bin and painted type
static int fcmp(const void*a,const void*b){float x=*(float*)a,y=*(float*)b;return x<y?-1:x>y;}
static inline int bin1(float v,int o,int full){int b=(v-lo0[o][full])*sc0[o][full];return v<lo0[o][full]?0:b>Q-1?Q-1:b;}
static void learn(void){
    uint64_t r=777;int n=0;
    for(int s=0;s<NS/160;s++){
        uint64_t sd=mix(r+=0x9e3779b97f4a7c15ull),lo,hi;rootsOf(sd,&lo,&hi);
        double X[16],Z[10];
        for(int i=0;i<16;i++)X[i]=(int)(mix(r+=0x9e3779b97f4a7c15ull)&0x3fff)-8192;
        for(int i=0;i<10;i++)Z[i]=(int)(mix(r+=0x9e3779b97f4a7c15ull)&0x3fff)-8192;
        for(int o=0;o<3;o++){int np=NPOF[o];Roots c=cseed(lo,hi,np);float f[160]={0};
            cadd(&c,np,0,1,X,16,Z,10,f,16,0);memcpy(sv[o][0]+n,f,sizeof f);
            cadd(&c,np,1,PAIRS[o],X,16,Z,10,f,16,0);memcpy(sv[o][1]+n,f,sizeof f);}
        biomesAt(sd,X,16,Z,10,sc+n,16,0);n+=160;
    }
    static float q[NS],h[Q][NCAT];
    for(int o=0;o<3;o++)for(int w=0;w<2;w++){
        memcpy(q,sv[o][w],n*sizeof*q);qsort(q,n,sizeof*q,fcmp);
        float a=q[n/100],b=q[n-n/100];lo0[o][w]=a;sc0[o][w]=Q/(b-a);
        memset(h,0,sizeof h);for(int i=0;i<n;i++)h[bin1(sv[o][w][i],o,w)][sc[i]]++;
        for(int b=0;b<Q;b++)for(int p=0;p<NCAT;p++){float v=0,tot=0;for(int a=0;a<NCAT;a++){v+=h[b][a]*cred[p][a];tot+=h[b][a];}mar[o][w][b][p]=tot?v/tot:.3f;}
    }
}

// ---- scanning every offset at once -----------------------------------------
typedef struct { int nt; int8_t t[3][CG*CG][Q]; float scale, base; } Scan; // per coarse cell and bin: how good that is for the drawing
static Scan R1, RB, R2;
static float pv[3][CG*CG][Q];          // values to pack: term, cell, bin
static void packBytes(Scan*S,int nt){
    float mid[3][CG*CG],mx=1e-9;S->nt=nt;S->base=0;
    for(int z=0;z<CG;z++){float row=0;for(int x=0;x<CG;x++)for(int t=0;t<nt;t++){float*p=pv[t][z*CG+x],a=p[0],b=p[0];
        for(int k=1;k<Q;k++){if(p[k]<a)a=p[k];if(p[k]>b)b=p[k];}mid[t][z*CG+x]=(a+b)/2;S->base+=(a+b)/2;row+=(b-a)/2;}if(row>mx)mx=row;}
    S->scale=mx/110; // so that one row of cells always fits in 8 bits
    for(int t=0;t<nt;t++)for(int i=0;i<CG*CG;i++)for(int b=0;b<Q;b++)S->t[t][i][b]=lroundf((pv[t][i][b]-mid[t][i])/S->scale);
}
static void pack(Scan*S,int nt,const int*o,const int*w){ // o = climates, w = 0 first pair only, 1 all of round 2
    memset(pv,0,sizeof pv);
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int c=target[z*G+x];if(!c)continue;int i=(z*CG/G)*CG+x*CG/G;
        for(int t=0;t<nt;t++)for(int b=0;b<Q;b++)pv[t][i][b]+=cw[z*G+x]*mar[o[t]][w[t]][b][c];}
    packBytes(S,nt);
}
// offsets up to m cells each way around (cx, cz), but never more than M from the middle; f starts at cx-m, cz-m
static Cand scan(const Scan*S,uint8_t f[3][FS*CS+64],int m,int cx,int cz){
    int no=2*m+1;int16_t u[2*MAXM+1][32];memset(u,0,no*sizeof*u);
    for(int z=0;z<CG;z++)for(int t=0;t<S->nt;t++){const int8_t(*T)[Q]=S->t[t]+z*CG;
#define TL(i) t##i=wasm_v128_load(T[i])
        v128_t TL(0),TL(1),TL(2),TL(3),TL(4),TL(5),TL(6),TL(7),TL(8),TL(9);
        for(int oz=0;oz<no;oz++){const uint8_t*r=f[t]+(z+oz)*FS;
#define SW(i) wasm_i8x16_swizzle(t##i,wasm_v128_load(r+i))
#define A8 wasm_i8x16_add
#define ROW A8(A8(A8(SW(0),SW(1)),A8(SW(2),SW(3))),A8(A8(A8(SW(4),SW(5)),A8(SW(6),SW(7))),A8(SW(8),SW(9))))
            for(int k=0;k<no;k+=16,r+=16){v128_t q=ROW;int16_t*w=u[oz]+k;
                wasm_v128_store(w,wasm_i16x8_add(wasm_v128_load(w),wasm_i16x8_extend_low_i8x16(q)));
                wasm_v128_store(w+8,wasm_i16x8_add(wasm_v128_load(w+8),wasm_i16x8_extend_high_i8x16(q)));}}}
    int best=-1<<30,bo=0; // ties go to the offset nearest the middle
    for(int oz=0;oz<no;oz++)for(int ox=0;ox<no;ox++){int x=abs(cx+ox-m),z=abs(cz+oz-m),s=u[oz][ox]*64-x-z;if(x<=M&&z<=M&&s>best){best=s;bo=oz*no+ox;}}
    return (Cand){0,best/64.f*S->scale+S->base,cx+bo%no-m,cz+bo/no-m,0};
}
static void tobins(const float*f,int n,int o,int w,uint8_t*out){
    v128_t l=F4(lo0[o][w]),s=F4(sc0[o][w]),top=wasm_i8x16_splat(Q-1);
    for(int i=0;i<n;i+=4){v128_t c=wasm_i32x4_trunc_sat_f32x4(MUL(wasm_f32x4_sub(wasm_v128_load(f+i),l),s));
        c=wasm_i16x8_narrow_i32x4(c,c);c=wasm_u8x16_min(wasm_u8x16_narrow_i16x8(c,c),top);wasm_v128_store32_lane(out+i,c,0);}
}
static uint8_t bb[3][FS*CS+64];
static double PP[MAXW][MX];             // coarse positions for each size
static int S4;                          // coarse side, rounded up to 4
static float ff[CS*CS+8*CS];            // round 1 leaves the first climate here for the middle round
static int orderB, fullB;               // what the middle round adds: another climate, or more detail of the same one
static void binrows(const float*f,int st,int S,int o,int w,uint8_t*b){for(int z=0;z<S;z++)tobins(f+z*st,st,o,w,b+z*FS);}
static Cand round1(const Oct o[2],int k){
    int S=CG+2*M,np=NPOF[order1];memset(ff,0,S4*S*sizeof*ff);padd(o,np,PP[k],S4,PP[k],S,ff,S4);
    binrows(ff,S4,S,order1,0,bb[0]);return scan(&R1,bb,M,0,0);
}
static Cand roundB(uint64_t lo,uint64_t hi,int k){ // right after round1 for the same seed and size
    int S=CG+2*M,np=NPOF[orderB];Roots c=cseed(lo,hi,np);
    if(fullB){cadd(&c,np,1,PAIRS[orderB],PP[k],S4,PP[k],S,ff,S4,0);binrows(ff,S4,S,orderB,1,bb[0]);}
    else{static float g[CS*CS+8*CS];memset(g,0,S4*S*sizeof*g);cadd(&c,np,0,1,PP[k],S4,PP[k],S,g,S4,0);binrows(g,S4,S,orderB,0,bb[1]);}
    return scan(&RB,bb,M,0,0);
}
// up to m cells around an offset
static Cand round2(uint64_t s,Cand at,int m){
    int S=CG+2*m,s4=(S+3)&~3;uint64_t lo,hi;rootsOf(s,&lo,&hi);double X[MX],Z[MX];
    for(int i=0;i<s4;i++){int j=i<S?i:S-1;X[i]=cpos(j+M-m+at.ox,W[at.k]);Z[i]=cpos(j+M-m+at.oz,W[at.k]);}
    static float f[CS*CS+8*CS];
    for(int t=0;t<3;t++){int np=NPOF[t];Roots c=cseed(lo,hi,np);memset(f,0,s4*S*sizeof*f);
        cadd(&c,np,0,PAIRS[t],X,s4,Z,S,f,s4,0);binrows(f,s4,S,t,1,bb[t]);}
    Cand c=scan(&R2,bb,m,at.ox,at.oz);c.k=at.k;c.seed=s;return c;
}

// layered (pre-1.18) area at a scale, returned as a pointer plus its origin
static int*layer(Generator*g,int scale,int x0,int z0,int x1,int z1,Range*r){
    int a=(int)floor((double)x0/scale),b=(int)floor((double)z0/scale);
    *r=(Range){scale,a,b,(int)floor((double)x1/scale)-a+1,(int)floor((double)z1/scale)-b+1,0,1};
    size_t n=getMinCacheSize(g,scale,r->sx,1,r->sz);
    if(n>lcap){free(lbuf);lbuf=malloc(n*sizeof(int));lcap=n;}
    memset(lbuf,0,n*sizeof(int));
    if(genBiomes(g,lbuf,*r))memset(lbuf,0,n*sizeof(int));
    return lbuf;
}
static inline int lget(const int*b,const Range*r,int x,int z){
    return b[((int)floor((double)z/r->scale)-r->z)*r->sx+(int)floor((double)x/r->scale)-r->x]&255;}
static const uint8_t kind[NCAT]={0,0,1,2,3,3,4,5,6,7,8,9,10,11,12,13,14,3,3,15,15};
// best offset for the layer in lbuf
static Cand layerScan(const Range*r,int k){
    int S=CG+2*M;for(int z=0;z<S;z++)for(int x=0;x<S;x++)bb[0][z*FS+x]=kind[catOf[lget(lbuf,r,PP[k][x]*4,PP[k][z]*4)]];
    Cand c=scan(&R1,bb,M,0,0);c.k=k;return c;
}
static void layerFor(Generator*g,int scale,int k,Range*r){int S=CG+2*M;layer(g,scale,PP[k][0]*4,PP[k][0]*4,PP[k][S-1]*4,PP[k][S-1]*4,r);}

// ---- islands ---------------------------------------------------------------
// Cell by cell, one big landmass can look much like four islands. So the water between separately
// painted islands counts for more, and every world is checked for islands that have grown together.
static const float GAP=1.5f, APART=.1f;      // extra weight of that water; share of the score for staying apart
#define GAPMAX 26                       // widest channel that gets extra weight, in drawn cells
#define MAXI 12
static int nIsl, islSize[MAXI+1];       // painted islands that are big enough to matter
static uint8_t isl[FG*FG], drawn[FG*FG];
static int isLand(int c){return c>=LAND;}
// labels connected land; returns how many pieces, sizes in n[]
static int pieces(const uint8_t*land,int side,int16_t*lab,int*n){
    static int q[G*G];int k=0;memset(lab,0,side*side*sizeof*lab);
    for(int i=0;i<side*side;i++){if(!land[i]||lab[i])continue;int a=0,b=0;lab[q[b++]=i]=++k;
        while(a<b){int c=q[a++],x=c%side,z=c/side;
            int t[4]={x?c-1:-1,x<side-1?c+1:-1,z?c-side:-1,z<side-1?c+side:-1};
            for(int j=0;j<4;j++)if(t[j]>=0&&land[t[j]]&&!lab[t[j]])lab[q[b++]=t[j]]=k;}
        n[k]=b;}
    return k;
}
static void findIslands(void){          // fills isl and multiplies the weight of channels in cw
    static uint8_t land[G*G];static int16_t lab[G*G];static int n[G*G+1],id[G*G+1];
    for(int i=0;i<G*G;i++)land[i]=isLand(target[i]);
    int k=pieces(land,G,lab,n);nIsl=0;memset(islSize,0,sizeof islSize);
    for(int i=1;i<=k;i++)id[i]=n[i]>=G*G/100&&nIsl<MAXI?++nIsl:0;
    memset(isl,0,sizeof isl);memset(drawn,0,sizeof drawn);
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int i=z*G+x,f=(z*FG/G)*FG+x*FG/G;if(target[i])drawn[f]=1;if(lab[i]&&id[lab[i]])isl[f]=id[lab[i]];}
    for(int f=0;f<FG*FG;f++)islSize[isl[f]]++;
    if(nIsl<2)return;
    static const int D[4][2]={{1,0},{0,1},{1,1},{1,-1}};
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int i=z*G+x;if(!isWater(target[i]))continue;float best=0;
        for(int d=0;d<4;d++){int hit[2]={0,0},len[2]={0,0};float st=d<2?1:1.414f;
            for(int e=0;e<2;e++)for(int t=1;t<GAPMAX;t++){int X=x+(e?-t:t)*D[d][0],Z=z+(e?-t:t)*D[d][1];if(X<0||Z<0||X>=G||Z>=G)break;
                if(lab[Z*G+X]){hit[e]=id[lab[Z*G+X]];len[e]=t;break;}}
            float w=(len[0]+len[1])*st;if(hit[0]&&hit[1]&&hit[0]!=hit[1]&&w<GAPMAX&&1-w/GAPMAX>best)best=1-w/GAPMAX;}
        if(best>0)cw[i]*=1+GAP*(best*2>1?1:best*2);}
}
// share of island pairs that are both there and not joined by land, inside the painted area
static float apart(const uint8_t*b,int row){
    static uint8_t land[FG*FG];static int16_t lab[FG*FG];static int n[FG*FG+1];static uint16_t over[MAXI+1][FG*FG+1];
    for(int z=0;z<FG;z++)for(int x=0;x<FG;x++)land[z*FG+x]=drawn[z*FG+x]&&isLand(b[z*row+x]);
    int k=pieces(land,FG,lab,n),main[MAXI+1],ok=0,all=0;
    for(int i=1;i<=nIsl;i++)memset(over[i],0,(k+1)*sizeof**over);
    for(int f=0;f<FG*FG;f++)if(isl[f]&&lab[f])over[isl[f]][lab[f]]++;
    for(int i=1;i<=nIsl;i++){int m=0;for(int j=1;j<=k;j++)if(over[i][j]>over[i][m]||!m)m=j;main[i]=m&&over[i][m]*4>=islSize[i]?m:0;}
    for(int i=1;i<=nIsl;i++)for(int j=i+1;j<=nIsl;j++){all++;ok+=main[i]&&main[j]&&main[i]!=main[j];}
    return (float)ok/all;
}

// ---- the fine grid ---------------------------------------------------------
typedef struct { double cx, cz, w; float s; } Place;
#define PD 2
#define FN (FG+2*PD)
static uint8_t fb[FN*FN];
static float fineSum(int ox,int oz){float s=0;const float(*v)[NCAT]=Vf;
    for(int z=0;z<FG;z++)for(int x=0;x<FG;x++,v++)s+=(*v)[fb[(z+PD+oz)*FN+x+PD+ox]];return s;}
static int inReach(double cx,double cz,double w){double m=(M+.5)*w/CG+1;return !M||fabs(cx)<=m&&fabs(cz)<=m;}
// best match within two fine cells of a place; leaves the biomes in fb and the nudge in *bx, *bz
static Place fineAt(uint64_t seed,Place p,int exact,int*bx,int*bz){
    double st=p.w/FG,X[FN],Z[FN];int K=M?PD:0;*bx=*bz=0;
    for(int i=0;i<FN;i++){X[i]=floor(p.cx+(i-PD-FG/2+.5)*st);Z[i]=floor(p.cz+(i-PD-FG/2+.5)*st);}
    if(modern){for(int i=0;i<FN;i++){X[i]=(int)X[i]>>2;Z[i]=(int)Z[i]>>2;}biomesAt(seed,X,FN,Z,FN,fb,FN,exact);}
    else{Range r;applySeed(&gen,DIM_OVERWORLD,seed);int*b=layer(&gen,st>=48?64:16,X[0],Z[0],X[FN-1],Z[FN-1],&r);
        for(int z=0;z<FN;z++)for(int x=0;x<FN;x++)fb[z*FN+x]=catOf[lget(b,&r,X[x],Z[z])];}
    float bs=-1;
    for(int oz=-K;oz<=K;oz++)for(int ox=-K;ox<=K;ox++){if((ox||oz)&&!inReach(p.cx+ox*st,p.cz+oz*st,p.w))continue;float s=fineSum(ox,oz);if(s>bs){bs=s;*bx=ox;*bz=oz;}}
    if(nIsl>1)bs=(1-APART)*bs+APART*apart(fb+(PD+*bz)*FN+PD+*bx,FN);
    return (Place){p.cx+*bx*st,p.cz+*bz*st,p.w,bs};
}
// exact score, then small changes of position and size for as long as they help
static Res polish(uint64_t seed,Place p){
    int bx,bz;p=fineAt(seed,p,1,&bx,&bz);
    for(int i=0;i<6;i++){Place b=p;
        if(M&&(abs(bx)==PD||abs(bz)==PD)){Place q=fineAt(seed,p,1,&bx,&bz);if(q.s>b.s&&inReach(q.cx,q.cz,q.w))b=q;}
        if(nW>1)for(int e=-1;e<=1;e+=2){Place t=p;t.w=p.w*(e<0?1/1.06:1.06);if(t.w<W[0]||t.w>W[nW-1])continue;
            int x,z;Place q=fineAt(seed,t,1,&x,&z);if(q.s>b.s&&inReach(q.cx,q.cz,q.w)){b=q;bx=x;bz=z;}}
        if(b.s<=p.s+1e-5)break;p=b;}
    // score once more exactly as it is reported: whole blocks, no nudge
    p.cx=round(p.cx);p.cz=round(p.cz);p.w=round(p.w);int m=M;M=0;p=fineAt(seed,p,1,&bx,&bz);M=m;
    int sh=0,shn=0,bi=0,bn=0;
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int t=target[z*G+x];if(!t)continue;
        int a=fb[(z*FG/G+PD)*FN+x*FG/G+PD];
        shn++;sh+=a==RIVER||isWater(t)==isWater(a);
        if(t!=OCEAN&&t!=LAND){bn++;bi+=a==t;}}
    return (Res){(uint32_t)seed,(uint32_t)(seed>>32),(int)p.cx,(int)p.cz,p.s,shn?(float)sh/shn:0,bn?(float)bi/bn:-1,(int)p.w};
}

// ---- how strict each round is ----------------------------------------------
// From a few hundred random worlds: what a round's score looks like for a given final score.
// Each round keeps the share of candidates that should still hold nearly all of the worlds
// good enough to make the list, given how well that round predicts the final score.
static float rho[3];                    // correlation with the final score: round 1, middle round, round 2
#define ARMS 4                          // how cautious to be: the search tries these side by side and favours the best
static const float SLACK[ARMS]={1.f,1.7f,2.4f,3.2f};
static float cut[ARMS][3], step[3];     // current limits, and how fast they follow the scores seen
static float floorF;
#define HORIZON 20
#define NCAL 320
static float corr(const float*F,const float*s,float*sd){
    double mF=0,m=0,v=0,c=0,e=0;for(int i=0;i<NCAL;i++){mF+=F[i]/NCAL;m+=s[i]/NCAL;}
    for(int i=0;i<NCAL;i++){v+=(F[i]-mF)*(F[i]-mF);c+=(F[i]-mF)*(s[i]-m);e+=(s[i]-m)*(s[i]-m);}
    *sd=sqrt(e/NCAL);return v>1e-9&&e>1e-9?c/sqrt(v*e):0;
}
static double upper(double z){return .5*erfc(z/1.4142135623730951);}
static double zOf(double p){double a=-8,b=8;for(int i=0;i<40;i++){double m=(a+b)/2;if(upper(m)>p)a=m;else b=m;}return a;}
static double share[ARMS][3];           // share of candidates kept in each round, of those that reach it
static void aim(double p){              // p = share of all candidates that can make the list
    double z=zOf(p>.02?.02:p);
    for(int a=0;a<ARMS;a++){double prev=1;
        for(int i=0;i<3;i++){double r=rho[i]<0?0:rho[i],k=upper(r*z-SLACK[a]*sqrt(1-r*r));if(k>prev)k=prev;share[a][i]=k/prev;prev=k;}}
}
// Good worlds found for the time spent, per arm, in slices of equal time. Only slices where the arms take
// turns are counted, so all of them are judged alike while the bar for "good" keeps rising.
static double good[ARMS], spent[ARMS], after[3], first, quicks[512], clock_, sliceEnd;
static float nearF; static int turn, counting;
static void costs(void){                // rough microseconds per candidate: round 1, and what follows each round
    int S=(CG+2*M)*(CG+2*M);first=.85/nW+.5+.0073*S;after[0]=fullB?2.7+.0146*S:1.2+.0095*S;after[1]=19;after[2]=200;
    memset(good,0,sizeof good);memset(spent,0,sizeof spent);memset(quicks,0,sizeof quicks);clock_=sliceEnd=turn=0;nearF=floorF;
}
static int pickArm(void){
    counting=turn<6*ARMS||turn%4==0;int a=0;
    if(counting){a=(turn<6*ARMS?turn:turn/4)%ARMS;turn++;return a;}
    turn++;double all=0,t=0,top=-1;for(int i=0;i<ARMS;i++){all+=good[i];t+=spent[i];}
    for(int i=0;i<ARMS;i++){double v=(good[i]+4)/(spent[i]+4*t/(all+1e-9));if(v>top){top=v;a=i;}} // start from "all equal"
    return a;
}
static void seeNear(void){              // "good" = the best so far, about 25 for each second spent
    double n=clock_/4e4,c=0;int i=511;while(i>0&&(c+=quicks[i])<n)i--;nearF=(i+1)/400.f;if(nearF<floorF)nearF=floorF;
}
// keeps the best share: the limit drifts to where exactly that share gets through
static inline int pass(int a,int i,float s){
    int ok=s>=cut[a][i];cut[a][i]+=step[i]*(ok?1-share[a][i]:-share[a][i]);if(ok){clock_+=after[i];if(counting)spent[a]+=after[i];}return ok;}
static void calibrate(void){
    static float s[NCAL],F[NCAL];static uint64_t sd[NCAL];uint64_t r=4242,lo,hi;int bx,bz;Oct o[2];
    static const int all[3]={0,1,2},ones[3]={1,1,1},zero[3]={0,0,0};pack(&R2,3,all,ones);
    for(int i=0;i<NCAL;i++){sd[i]=mix(r+=0x9e3779b97f4a7c15ull);Cand q=round2(sd[i],(Cand){0,0,0,0,i%nW},M);s[i]=q.s;
        double w=W[q.k];F[i]=fineAt(sd[i],(Place){q.ox*w/CG,q.oz*w/CG,w},0,&bx,&bz).s;}
    float sd1,best=-2,bs=0;rho[2]=corr(F,s,&step[2]);
    int pick=0;
    for(order1=0;order1<3;order1++){pack(&R1,1,&order1,zero);
        for(int i=0;i<NCAL;i++){rootsOf(sd[i],&lo,&hi);Roots c=cseed(lo,hi,NPOF[order1]);pairOf(&c,NPOF[order1],0,o,0);s[i]=round1(o,i%nW).s;}
        float q=corr(F,s,&sd1);if(q>best){best=q;bs=sd1;pick=order1;}}
    order1=pick;rho[0]=best;step[0]=bs;pack(&R1,1,&order1,zero);
    best=-2;
    for(int t=0;t<3;t++){orderB=t;fullB=t==order1;int oo[2]={order1,t};
        if(fullB)pack(&RB,1,&t,ones);else pack(&RB,2,oo,zero);
        for(int i=0;i<NCAL;i++){rootsOf(sd[i],&lo,&hi);Roots c=cseed(lo,hi,NPOF[order1]);pairOf(&c,NPOF[order1],0,o,0);round1(o,i%nW);s[i]=roundB(lo,hi,i%nW).s;}
        float q=corr(F,s,&sd1);if(q>best){best=q;bs=sd1;pick=t;}}
    orderB=pick;fullB=pick==order1;rho[1]=best;step[1]=bs;{int oo[2]={order1,orderB};if(fullB)pack(&RB,1,&orderB,ones);else pack(&RB,2,oo,zero);}
    qsort(F,NCAL,sizeof*F,fcmp);floorF=F[NCAL-NCAL/50];for(int i=0;i<3;i++){step[i]*=.1f;for(int a=0;a<ARMS;a++)cut[a][i]=0;}costs(); // before there are results: beat the best 2% of random worlds
}

static float mine[12];                  // best scores of this worker since the drawing was set
static float toBeat(float bar){return mine[11]>bar?mine[11]:bar;}
static void note(float s){int i=11;if(s<=mine[11])return;while(i>0&&mine[i-1]<s){mine[i]=mine[i-1];i--;}mine[i]=s;}

static int learned; // learning waits for the first drawing, so workers that only draw maps skip it
API(setup) void setup(int mc){
    cats();credits();MC=mc;modern=mc>MC_1_17;
    setupGenerator(&gen,mc,modern?0:FORCE_OCEAN_VARIANTS);
    setupGenerator(&genL,mc,0);
    learned=0;memset(box,0,sizeof box);
}

// sizes: 0 = only this width, 1 = about 70% to 140%, 2 = half to double
API(setTarget) int setTarget(int width,int margin,int sizes){
    if(modern&&!learned){learn();learned=1;}
    memcpy(target,tbuf,G*G);M=margin>MAXM?MAXM:margin;S4=(CG+2*M+3)&~3;
    int half=sizes>1?4:sizes>0?2:0;nW=2*half+1;
    for(int k=0;k<nW;k++){W[k]=lround(width*pow(2,(k-half)/4.));for(int i=0;i<S4;i++)PP[k][i]=cpos(i<CG+2*M?i:CG+2*M-1,W[k]);}
    int n[NCAT]={0},tot=0;
    for(int i=0;i<G*G;i++){if(target[i]>=RIVER)target[i]=0;n[target[i]]++;}
    for(int i=0;i<G*G;i++){int c=target[i];cw[i]=c?1/sqrtf(n[c]):0;tot+=c>0;}
    if(!tot)return 0;
    findIslands();float sum=0;for(int i=0;i<G*G;i++)sum+=cw[i];for(int i=0;i<G*G;i++)cw[i]/=sum;
    memset(mine,0,sizeof mine);memset(Vk,0,sizeof Vk);memset(Vf,0,sizeof Vf);memset(act,0,sizeof act);
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){
        int c=target[z*G+x];if(!c)continue;float w=cw[z*G+x];
        int i=(z*CG/G)*CG+x*CG/G,f=(z*FG/G)*FG+x*FG/G;act[i]=1;
        for(int a=0;a<NCAT;a++){Vk[i][a]+=w*cred[c][a];Vf[f][a]+=w*cred[c][a];}
    }
    if(!modern){ // biomes go straight into the scan; there are 16 kinds before 1.18, with river and beach as one
        for(int i=0;i<CG*CG;i++)for(int a=1;a<NCAT;a++)if(a!=LAND&&a!=CHERRY&&a!=DAPPLED&&a!=BEACH)pv[0][i][kind[a]]=Vk[i][a];
        packBytes(&R1,1);return tot;}
    calibrate();
    return tot;
}

static int nres;
static void keep(Res r){ // the best 8 of this call, best first
    int i=nres;if(nres<8)nres++;else if(r.score<=res[7].score)return;else i=7;
    while(i>0&&res[i-1].score<r.score){res[i]=res[i-1];i--;}res[i]=r;
}
static void runModern(uint64_t base,int n,float bar,double seen){
    int np=NPOF[order1],bx,bz,m2=M<2?M:2;uint64_t lo,hi;Oct o[2];float goal=toBeat(bar);if(goal<floorF)goal=floorF;
    {// be as strict as a search of at least HORIZON seconds needs: what a relaxed start finds is soon pushed off the list
    double ahead=HORIZON*1e6/(first*nW*1.5);aim(12/((seen>ahead?seen:ahead)*nW));}
    static int arm;
    for(int i=0;i<n;i++){
        uint64_t s=mix(base+(uint64_t)i*0x9e3779b97f4a7c15ull);rootsOf(s,&lo,&hi);Roots c=cseed(lo,hi,np);pairOf(&c,np,0,o,0);
        if(clock_>=sliceEnd){arm=pickArm();seeNear();sliceEnd=clock_+5000;}
        Place top={0,0,0,-1};
        for(int k=0;k<nW;k++){
            clock_+=first;if(counting)spent[arm]+=first;if(!pass(arm,0,round1(o,k).s))continue;
            Cand q=roundB(lo,hi,k);q.k=k;if(!pass(arm,1,q.s))continue;
            q=round2(s,q,m2);if(!pass(arm,2,q.s))continue;
            double w=W[k];Place p=fineAt(s,(Place){q.ox*w/CG,q.oz*w/CG,w},0,&bx,&bz);{int b=p.s*400;quicks[b>511?511:b<0?0:b]++;}if(counting&&p.s>=nearF)good[arm]++;if(p.s>top.s)top=p;}
        // only the best size of a seed goes on; changing the size a little adds about 0.01
        if(top.s<goal-(nW>1?.016f:.006f))continue;
        Res r=polish(s,top);if(r.score>toBeat(bar)){note(r.score);keep(r);if(toBeat(bar)>goal)goal=toBeat(bar);}
    }
}
static int cmp(const void*a,const void*b){float x=((Cand*)a)->s,y=((Cand*)b)->s;return x<y?1:x>y?-1:0;}
static void runLayered(uint64_t base,int n,float bar){
    static Cand L[4096*MAXW];int m=0;Range r;
    for(int i=0;i<n;i++){uint64_t s=mix(base+(uint64_t)i*0x9e3779b97f4a7c15ull);applySeed(&genL,DIM_OVERWORLD,s);
        for(int k=nW-1,had=0;k>=0;k--){int sc=W[k]>=1800?256:64;
            if(sc!=had)layerFor(&genL,sc,k,&r);had=sc; // the widest layer holds the smaller sizes too
            L[m]=layerScan(&r,k);L[m++].seed=s;}}
    qsort(L,m,sizeof*L,cmp);m=m/100>4?m/100:4;
    for(int i=0;i<m;i++){uint64_t s=L[i].seed;applySeed(&gen,DIM_OVERWORLD,s);layerFor(&gen,64,L[i].k,&r);L[i]=layerScan(&r,L[i].k);L[i].seed=s;}
    qsort(L,m,sizeof*L,cmp);
    for(int i=0;i<2;i++){double w=W[L[i].k];Res r=polish(L[i].seed,(Place){L[i].ox*w/CG,L[i].oz*w/CG,w,0});if(r.score>toBeat(bar)){note(r.score);keep(r);}}
}
// Examine n seeds starting from a 64-bit position, looking for scores above `bar`.
// Returns how many results were written, best first.
API(run) int run(uint32_t lo,uint32_t hi,int n,float bar,double seen){
    uint64_t base=((uint64_t)hi<<32)|lo;if(n>4096)n=4096;nres=0;
    if(modern)runModern(base,n,bar,seen);else runLayered(base,n,bar);
    return nres;
}

// biome ids for a preview, n*n pixels over `width` blocks centred on cx,cz
API(render) void render(uint32_t lo,uint32_t hi,int cx,int cz,int width,int n){
    uint64_t s=((uint64_t)hi<<32)|lo;double st=(double)width/n;
    applySeed(&gen,DIM_OVERWORLD,s);
#define PX(i,c0) ((int)floor(c0+((i)-n/2.+.5)*st))
    if(modern){uint64_t d=0;for(int z=0;z<n;z++)for(int x=0;x<n;x++)
        ibuf[z*n+x]=sampleBiomeNoise(&gen.bn,NULL,PX(x,cx)>>2,64,PX(z,cz)>>2,&d,0);
    }else{int sc=st>=48?64:st>=10?16:4;Range r;int*b=layer(&gen,sc,PX(0,cx),PX(0,cz),PX(n-1,cx),PX(n-1,cz),&r);
        for(int z=0;z<n;z++)for(int x=0;x<n;x++)ibuf[z*n+x]=lget(b,&r,PX(x,cx),PX(z,cz));}
}

// self-test: how many of 1600 points differ from what cubiomes itself gives
API(check) int check(uint32_t lo,uint32_t hi){
    uint64_t s=((uint64_t)hi<<32)|lo;double X[40],Z[40];for(int i=0;i<40;i++){X[i]=i*137-2600;Z[i]=i*101-2100;}
    static uint8_t o[1600];biomesAt(s,X,40,Z,40,o,40,1);applySeed(&gen,DIM_OVERWORLD,s);int bad=0;
    for(int z=0;z<40;z++)for(int x=0;x<40;x++)bad+=o[z*40+x]!=catOf[sampleBiomeNoise(&gen.bn,NULL,X[x],0,Z[z],NULL,SAMPLE_NO_SHIFT|SAMPLE_NO_DEPTH)&255];
    return bad;
}

