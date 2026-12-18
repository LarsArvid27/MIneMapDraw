// Seed search engine: matches a painted map against Minecraft worlds in rounds.
// Each round looks at fewer seeds in more detail:
//   1. one pair of noise octaves of the climate that says most about the drawing
//   2. the rest of that climate
//   3. land/ocean, temperature and humidity together
//   4. real biomes on a 10 x 10 grid
//   5. real biomes on a 40 x 40 grid, nudged to the best position
// Minecraft 1.17 and older has no climate noise, so it goes from a rough layer map to 4 and 5.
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
#define NC 7
#define NT 5
#define NH 5
#define NBIN (NC*NT*NH)
#define MAXM 12
#define CS (CG+2*MAXM)
enum {ANY,OCEAN,WARM,FROZEN,LAND,PLAINS,FOREST,DARK,TAIGA,SNOWY,MOUNT,DESERT,SAVANNA,BADLANDS,JUNGLE,SWAMP,MUSH,CHERRY,DAPPLED,RIVER,BEACH};

static uint8_t catOf[256];
static float cred[NCAT][NCAT];
static int MC, modern, W=4096, M=2, order1;
static Generator gen, genL;
static uint8_t target[G*G];
static float wcat[NCAT];
static float tab[NBIN][NCAT], tabC[NC][NCAT], tabT[NT][NCAT], tabH[NH][NCAT];
static float Vb[CG*CG][NBIN], Vk[CG*CG][NCAT];
static float Vf[FG*FG][NCAT];
static uint8_t act[CG*CG];
static int *lbuf; static size_t lcap;

typedef struct { uint64_t seed; float s; int ox, oz; } Cand;
typedef struct { uint32_t lo, hi; int cx, cz; float score, shape, biome; int pad; } Res;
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
static int binC(double v){return v<-1.05?0:v<-.455?1:v<-.19?2:v<-.11?3:v<.03?4:v<.3?5:6;}
static int binT(double v){return v<-.45?0:v<-.15?1:v<.2?2:v<.55?3:4;}
static int binH(double v){return v<-.35?0:v<-.1?1:v<.1?2:v<.3?3:4;}
static uint64_t mix(uint64_t z){z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}

// ---- fast climate noise (1.18+) -------------------------------------------
// Same results as cubiomes, but a whole grid is sampled at once: points in the
// same noise cell share its corners, and rows and columns share their set-up.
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
static void oinit(Oct*o,uint64_t lo,uint64_t hi,double amp,double lac){
    Xoroshiro r={lo,hi};
    o->a=xNextDouble(&r)*256;double b=xNextDouble(&r)*256;o->c=xNextDouble(&r)*256;
    uint8_t*d=o->d;v128_t q=wasm_i8x16_const(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),st=wasm_i8x16_splat(16);
    for(int i=0;i<256;i+=16,q=wasm_i8x16_add(q,st))wasm_v128_store(d+i,q);
    for(int i=0;i<256;i++){int j=xNextInt(&r,256-i)+i;uint8_t n=d[i];d[i]=d[j];d[j]=n;}
    d[256]=d[0];int h=(int)b;float f=b-h;o->h2=h;o->d2=f;o->t2=f*f*f*(f*(f*6-15)+10);o->amp=amp;o->lac=lac;
}
// smoothed gradients a*dx + b*dz + c for each of the 16 perlin directions
static const float GX[16]={1,-1,1,-1,1,-1,1,-1,0,0,0,0,1,0,-1,0},GY[16]={1,1,-1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1},GZ[16]={0,0,0,0,1,1,-1,-1,1,1,-1,-1,0,1,0,-1};
#define MX 48
// adds one octave over the grid px[] x pz[] into out (row length st)
static void oadd(const Oct*o,const double*X,int nx,const double*Z,int nz,double f,float norm,float*out,int st){
    static float dx[MX],tx[MX],LA[2][2*MX],LB[2][2*MX],LC[2][2*MX];static int l[MX],r[MX];static uint8_t g0[2*MX],g1[2*MX];
    double k=f*o->lac;int n=0,lastc=-1<<30;
    const uint8_t*d=o->d;
    for(int j=0;j<nx;j++){double p=X[j]*k+o->a;double fl=__builtin_floor(p);int c=(int)fl;float u=p-fl;dx[j]=u;tx[j]=u*u*u*(u*(u*6-15)+10);
        for(int e=0;e<2;e++){int cc=c+e,ix;
            if(n&&cc==lastc)ix=n-1;else if(n>1&&cc==lastc-1)ix=n-2;
            else{uint8_t h=d[cc&255]+o->h2;g0[n]=d[h];g1[n]=d[h+1];ix=n++;lastc=cc;}
            if(e)r[j]=ix;else l[j]=ix;}}
    float d2=o->d2,t2=o->t2,A[2*MX],K[2*MX];int have[2]={-1<<30,-1<<30};
    float am=o->amp*norm;
    for(int z=0;z<nz;z++){double p=Z[z]*k+o->c,fl=__builtin_floor(p);int c=(int)fl;float dz=p-fl,tz=dz*dz*dz*(dz*(dz*6-15)+10);
        for(int e=0;e<2;e++){int s=(c+e)&1;if(have[s]==c+e)continue;have[s]=c+e;uint8_t h3=c+e;
            for(int i=0;i<n;i++){int a=d[(uint8_t)(g0[i]+h3)]&15,b=d[(uint8_t)(g1[i]+h3)]&15;
                LA[s][i]=GX[a]+t2*(GX[b]-GX[a]);LB[s][i]=GZ[a]+t2*(GZ[b]-GZ[a]);float ya=GY[a]*d2,yb=GY[b]*(d2-1);LC[s][i]=ya+t2*(yb-ya);}}
        int s0=c&1,s1=s0^1;
        for(int i=0;i<n;i++){float k0=LB[s0][i]*dz+LC[s0][i],k1=LB[s1][i]*(dz-1)+LC[s1][i];A[i]=LA[s0][i]+tz*(LA[s1][i]-LA[s0][i]);K[i]=k0+tz*(k1-k0);}
        float*w=out+z*st;
        for(int j=0;j<nx;j++){int a=l[j],b=r[j];float u=A[a]*dx[j]+K[a],v=A[b]*(dx[j]-1)+K[b];w[j]+=am*(u+tx[j]*(v-u));}
    }
}
typedef struct{uint64_t al,ah,bl,bh;}Roots;
static Roots cseed(uint64_t xlo,uint64_t xhi,int np){Xoroshiro r={xlo^CL[np].lo,xhi^CL[np].hi};Roots c;c.al=xNextLong(&r);c.ah=xNextLong(&r);c.bl=xNextLong(&r);c.bh=xNextLong(&r);return c;}
// octave pairs [k0,k1) (counting only non-zero ones) of one climate
static void cadd(const Roots*c,int np,int k0,int k1,const double*X,int nx,const double*Z,int nz,float*out,int st){
    const Clim*q=&CL[np];double per=(double)(1<<(q->len-1))/((1<<q->len)-1);int n=0;Oct o;
    for(int i=0;i<q->len;i++){if(q->amp[i]==0)continue;if(n>=k1)break;if(n++<k0)continue;
        double lac=1./(1<<-(q->omin+i)),a=q->amp[i]*per/(1<<i);const uint64_t*m=OS[16+q->omin+i];
        oinit(&o,c->al^m[0],c->ah^m[1],a,lac);oadd(&o,X,nx,Z,nz,1,q->norm,out,st);
        oinit(&o,c->bl^m[0],c->bh^m[1],a,lac);oadd(&o,X,nx,Z,nz,337./331,q->norm,out,st);}
}
static void rootsOf(uint64_t s,uint64_t*lo,uint64_t*hi){Xoroshiro r;xSetSeed(&r,s);*lo=xNextLong(&r);*hi=xNextLong(&r);}

// painted-map categories of real surface biomes over a grid (positions in 1:4 units)
static void biomesAt(uint64_t s,const double*X,int nx,const double*Z,int nz,uint8_t*out,int st){
    static float v[5][MX*MX];uint64_t lo,hi;rootsOf(s,&lo,&hi);memset(v,0,sizeof v);
    for(int np=0;np<5;np++){Roots c=cseed(lo,hi,np);cadd(&c,np,0,9,X,nx,Z,nz,v[np],MX);}
    uint64_t d=0;for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){int i=z*MX+x;int64_t p[6]={(int64_t)(1e4f*v[0][i]),(int64_t)(1e4f*v[1][i]),(int64_t)(1e4f*v[2][i]),(int64_t)(1e4f*v[3][i]),0,(int64_t)(1e4f*v[4][i])};
        out[z*st+x]=catOf[climateToBiome(MC,(uint64_t*)p,&d)&255];}
}

#define Q 16            // value bins per climate, so a lookup fits one SIMD register
#define NS 75000        // samples used to learn what climates turn into
static float edge[2][Q-1];
static float sv[3][2][NS];
static uint8_t sc[NS], T8[2][CG*CG][Q];
static float sT[2];
static const int NPOF[3]={2,0,1};       // search order -> climate
static int fcmp(const void*a,const void*b){float x=*(float*)a,y=*(float*)b;return x<y?-1:x>y;}

// learn what each climate value usually turns into for this version
static void learn(void){
    uint64_t r=777;int n=0;
    for(int s=0;s<NS/150;s++){
        uint64_t sd=mix(r+=0x9e3779b97f4a7c15ull),lo,hi;rootsOf(sd,&lo,&hi);
        double X[15],Z[10];
        for(int i=0;i<15;i++)X[i]=(int)(mix(r+=0x9e3779b97f4a7c15ull)&0x3fff)-8192;
        for(int i=0;i<10;i++)Z[i]=(int)(mix(r+=0x9e3779b97f4a7c15ull)&0x3fff)-8192;
        for(int o=0;o<3;o++){int np=NPOF[o];Roots c=cseed(lo,hi,np);float f[150]={0};
            cadd(&c,np,0,1,X,15,Z,10,f,15);memcpy(sv[o][0]+n,f,sizeof f);
            cadd(&c,np,1,o?2:3,X,15,Z,10,f,15);memcpy(sv[o][1]+n,f,sizeof f);}
        biomesAt(sd,X,15,Z,10,sc+n,15);n+=150;
    }
    static float m[NBIN][NCAT],c1[NC][NCAT],t1[NT][NCAT],h1[NH][NCAT];
    memset(m,0,sizeof m);memset(c1,0,sizeof c1);memset(t1,0,sizeof t1);memset(h1,0,sizeof h1);
    for(int i=0;i<NS;i++){int a=sc[i],c=binC(sv[0][1][i]),t=binT(sv[1][1][i]),h=binH(sv[2][1][i]);
        m[(c*NT+t)*NH+h][a]++;c1[c][a]++;t1[t][a]++;h1[h][a]++;}
#define EXPECT(T,N,K,PR) for(int b=0;b<K;b++){float tot=0;for(int a=0;a<NCAT;a++)tot+=N[b][a];\
    for(int p=0;p<NCAT;p++){float v=0;for(int a=0;a<NCAT;a++)v+=N[b][a]*cred[p][a];T[b][p]=tot>0?(v+4*(PR))/(tot+4):(PR);}}
    EXPECT(tabC,c1,NC,.3f) EXPECT(tabT,t1,NT,.3f) EXPECT(tabH,h1,NH,.3f)
    EXPECT(tab,m,NBIN,tabC[b/(NT*NH)][p])
}
// expected match per painted type for 16 equally filled bins of the first climate
static void quantiles(int o,int full,float*e,float t[Q][NCAT]){
    static float q[NS];memcpy(q,sv[o][full],sizeof q);qsort(q,NS,sizeof*q,fcmp);
    for(int i=1;i<Q;i++)e[i-1]=q[NS/Q*i];
    static float n[Q][NCAT];memset(n,0,sizeof n);
    for(int i=0;i<NS;i++){int b=0;for(int k=0;k<Q-1;k++)b+=sv[o][full][i]>e[k];n[b][sc[i]]++;}
    for(int b=0;b<Q;b++)for(int p=0;p<NCAT;p++){float v=0,tot=0;
        for(int a=0;a<NCAT;a++){v+=n[b][a]*cred[p][a];tot+=n[b][a];}t[b][p]=tot?v/tot:0;}
}
// the same as byte tables per coarse cell of the drawing
static void bytes(int w,float t[Q][NCAT]){
    static float v[CG*CG][Q];memset(v,0,sizeof v);float mx=1e-9;
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int c=target[z*G+x];if(!c)continue;
        int i=(z*CG/G)*CG+x*CG/G;for(int b=0;b<Q;b++)v[i][b]+=wcat[c]*t[b][c];}
    for(int i=0;i<CG*CG;i++)for(int b=0;b<Q;b++)if(v[i][b]>mx)mx=v[i][b];
    sT[w]=mx/255;
    for(int i=0;i<CG*CG;i++)for(int b=0;b<Q;b++)T8[w][i][b]=(uint8_t)(v[i][b]*255/mx+.5f);
}

static int learned; // learning waits for the first drawing, so workers that only draw maps skip it
API(setup) void setup(int mc){
    cats();credits();MC=mc;modern=mc>MC_1_17;
    setupGenerator(&gen,mc,modern?0:FORCE_OCEAN_VARIANTS);
    setupGenerator(&genL,mc,0);
    learned=0;
}

API(setTarget) int setTarget(int width,int margin){
    if(modern&&!learned){learn();learned=1;}
    memcpy(target,tbuf,G*G);W=width;M=margin>MAXM?MAXM:margin;
    int n[NCAT]={0},tot=0;
    for(int i=0;i<G*G;i++){if(target[i]>=RIVER)target[i]=0;n[target[i]]++;}
    float sum=0;
    for(int c=1;c<NCAT;c++)if(n[c]){wcat[c]=1/sqrtf(n[c]);sum+=n[c]*wcat[c];tot+=n[c];}else wcat[c]=0;
    wcat[0]=0;if(!tot)return 0;
    for(int c=1;c<NCAT;c++)wcat[c]/=sum;
    memset(Vb,0,sizeof Vb);memset(Vk,0,sizeof Vk);memset(Vf,0,sizeof Vf);memset(act,0,sizeof act);
    // which climate says most about this drawing?
    float sp[3]={0};
    for(int c=1;c<NCAT;c++)if(n[c]){
        float*t[3]={&tabC[0][c],&tabT[0][c],&tabH[0][c]};int k[3]={NC,NT,NH};
        for(int j=0;j<3;j++){float lo=9,hi=-9;for(int b=j?0:1;b<k[j];b++){float v=t[j][b*NCAT];if(v<lo)lo=v;if(v>hi)hi=v;}sp[j]+=(hi-lo)*wcat[c]*n[c];}
    }
    order1=sp[0]*1.15f>=sp[1]&&sp[0]*1.15f>=sp[2]?0:sp[1]>=sp[2]?1:2;
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){
        int c=target[z*G+x];if(!c)continue;float w=wcat[c];
        int i=(z*CG/G)*CG+x*CG/G,f=(z*FG/G)*FG+x*FG/G;act[i]=1;
        if(modern)for(int b=0;b<NBIN;b++)Vb[i][b]+=w*tab[b][c];
        for(int a=0;a<NCAT;a++){Vk[i][a]+=w*cred[c][a];Vf[f][a]+=w*cred[c][a];}
    }
    if(modern)for(int k=0;k<2;k++){float t[Q][NCAT];quantiles(order1,k,edge[k],t);bytes(k,t);}
    return tot;
}

// best offset of the coarse drawing inside a (CG+2m)^2 field of small ints
static Cand best(const uint8_t*f,const float*V,int stride){
    int S=CG+2*M;Cand c={0,-1,0,0};
    for(int oz=0;oz<=2*M;oz++)for(int ox=0;ox<=2*M;ox++){
        float s=0;const float*v=V;
        for(int z=0;z<CG;z++){const uint8_t*r=f+(z+oz)*S+ox;for(int x=0;x<CG;x++,v+=stride)s+=v[r[x]];}
        // tiny preference for staying near the middle
        s-=.0015f*(abs(ox-M)+abs(oz-M));
        if(s>c.s){c.s=s;c.ox=ox-M;c.oz=oz-M;}
    }
    return c;
}
static int cmp(const void*a,const void*b){float x=((Cand*)a)->s,y=((Cand*)b)->s;return x<y?1:x>y?-1:0;}
static inline int cpos(int i){return (int)(((i-M+.5)/CG-.5)*W/4);}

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
static void layerField(Generator*g,uint64_t s,int scale,uint8_t*f){
    int S=CG+2*M;Range r;applySeed(g,DIM_OVERWORLD,s);
    int*b=layer(g,scale,cpos(0)*4,cpos(0)*4,cpos(S-1)*4,cpos(S-1)*4,&r);
    for(int z=0;z<S;z++)for(int x=0;x<S;x++)f[z*S+x]=catOf[lget(b,&r,cpos(x)*4,cpos(z)*4)];
}

static Res fine(Cand c){
    enum{P=2,S=FG+2*P};static uint8_t f[S*S];
    double cx=(double)c.ox*W/CG,cz=(double)c.oz*W/CG,st=(double)W/FG;
    int K=M?P:0;
    int*b=0;Range r;
#define FX(i,c0) ((int)floor(c0+((i)-P-FG/2+.5)*st))
    if(!modern){applySeed(&gen,DIM_OVERWORLD,c.seed);b=layer(&gen,st>=48?64:16,FX(0,cx),FX(0,cz),FX(S-1,cx),FX(S-1,cz),&r);}
    if(modern){double X[S],Z[S];for(int i=0;i<S;i++){X[i]=FX(i,cx)>>2;Z[i]=FX(i,cz)>>2;}biomesAt(c.seed,X,S,Z,S,f,S);}
    else for(int z=P-K;z<S-P+K;z++)for(int x=P-K;x<S-P+K;x++)f[z*S+x]=catOf[lget(b,&r,FX(x,cx),FX(z,cz))];
    float bs=-1;int bx=0,bz=0;
    for(int oz=-K;oz<=K;oz++)for(int ox=-K;ox<=K;ox++){
        float s=0;const float(*v)[NCAT]=Vf;
        for(int z=0;z<FG;z++)for(int x=0;x<FG;x++,v++)s+=(*v)[f[(z+P+oz)*S+x+P+ox]];
        if(s>bs){bs=s;bx=ox;bz=oz;}
    }
    int sh=0,shn=0,bi=0,bn=0;
    for(int z=0;z<G;z++)for(int x=0;x<G;x++){int p=target[z*G+x];if(!p)continue;
        int a=f[(z*FG/G+P+bz)*S+x*FG/G+P+bx];
        shn++;sh+=a==RIVER||isWater(p)==isWater(a);
        if(p!=OCEAN&&p!=LAND){bn++;bi+=a==p;}}
    Res o={(uint32_t)c.seed,(uint32_t)(c.seed>>32),(int)round(cx+bx*st),(int)round(cz+bz*st),bs,shn?(float)sh/shn:0,bn?(float)bi/bn:-1,0};
    return o;
}

// which of the 16 bins each value falls in
static void tobins(const float*f,int n,const float*e,uint8_t*o){
    for(int i=0;i<n;i+=4){v128_t v=wasm_v128_load(f+i),c=wasm_i32x4_splat(0);for(int k=0;k<Q-1;k++)c=wasm_i32x4_sub(c,wasm_f32x4_gt(v,wasm_f32x4_splat(e[k])));
        c=wasm_i16x8_narrow_i32x4(c,c);c=wasm_i8x16_narrow_i16x8(c,c);wasm_v128_store32_lane(o+i,c,0);}
}
// best offset for byte tables: 16 offsets are scored at once
static Cand best8(const uint8_t*f,int S,int w){
    int no=2*M+1,nv=(no+15)/16;Cand c={0,-1,0,0};
    for(int oz=0;oz<no;oz++){v128_t a[4]={wasm_i32x4_splat(0),wasm_i32x4_splat(0),wasm_i32x4_splat(0),wasm_i32x4_splat(0)};
        for(int z=0;z<CG;z++){const uint8_t*r=f+(z+oz)*S;for(int x=0;x<CG;x++){int i=z*CG+x;if(!act[i])continue;v128_t t=wasm_v128_load(T8[w][i]);
            for(int k=0;k<nv;k++){v128_t q=wasm_i8x16_swizzle(t,wasm_v128_load(r+x+16*k));a[2*k]=wasm_i16x8_add(a[2*k],wasm_u16x8_extend_low_u8x16(q));a[2*k+1]=wasm_i16x8_add(a[2*k+1],wasm_u16x8_extend_high_u8x16(q));}}}
        uint16_t u[32];memcpy(u,a,64);
        for(int ox=0;ox<no;ox++){float s=u[ox]*sT[w]-.0015f*(abs(ox-M)+abs(oz-M));if(s>c.s){c.s=s;c.ox=ox-M;c.oz=oz-M;}}}
    return c;
}
#define BATCH 4096
#define FS (CS+32)      // row length with room for 32-byte reads
static Cand L[BATCH];
enum {KEEP1=5,KEEP2=10,KEEP3=8,FINAL=2}; // each round keeps one seed in this many; FINAL get the full check

static int runModern(uint64_t base,int n){
    static float f[CS*CS+8],g[3][CS*CS+8];static uint8_t b8[FS*CS+64],fb[CS*CS];
    int S=CG+2*M,S4=(S+3)&~3,np=NPOF[order1];uint64_t lo,hi;
    double P[MX];for(int i=0;i<S;i++)P[i]=cpos(i);
    for(int round=0;round<2;round++){
        for(int i=0;i<n;i++){
            uint64_t s=round?L[i].seed:mix(base+(uint64_t)i*0x9e3779b97f4a7c15ull);
            rootsOf(s,&lo,&hi);Roots c=cseed(lo,hi,np);memset(f,0,S4*S*sizeof*f);
            cadd(&c,np,0,round?(order1?2:3):1,P,S,P,S,f,S4);
            for(int z=0;z<S;z++)tobins(f+z*S4,S4,edge[round],b8+z*FS);
            L[i]=best8(b8,FS,round);L[i].seed=s;}
        qsort(L,n,sizeof*L,cmp);n=n/(round?KEEP2:KEEP1);if(n<FINAL)n=FINAL;
    }
    for(int i=0;i<n;i++){
        uint64_t s=L[i].seed;rootsOf(s,&lo,&hi);memset(g,0,sizeof g);
        for(int k=0;k<3;k++){Roots c=cseed(lo,hi,k);cadd(&c,k,0,k==2?3:2,P,S,P,S,g[k],S);}
        for(int j=0;j<S*S;j++)fb[j]=(binC(g[2][j])*NT+binT(g[0][j]))*NH+binH(g[1][j]);
        L[i]=best(fb,&Vb[0][0],NBIN);L[i].seed=s;}
    qsort(L,n,sizeof*L,cmp);n/=KEEP3;if(n<FINAL)n=FINAL;
    for(int i=0;i<n;i++){
        uint8_t a[CG*CG];double X[CG],Z[CG];float v=0;
        for(int j=0;j<CG;j++){X[j]=cpos(j+M+L[i].ox);Z[j]=cpos(j+M+L[i].oz);}
        biomesAt(L[i].seed,X,CG,Z,CG,a,CG);
        for(int j=0;j<CG*CG;j++)if(act[j])v+=Vk[j][a[j]];
        L[i].s=v;}
    return n;
}
static int runLayered(uint64_t base,int n){
    static uint8_t f[CS*CS];
    for(int i=0;i<n;i++){uint64_t s=mix(base+(uint64_t)i*0x9e3779b97f4a7c15ull);
        layerField(&genL,s,W>=2048?256:64,f);L[i]=best(f,&Vk[0][0],NCAT);L[i].seed=s;}
    qsort(L,n,sizeof*L,cmp);n=n/100>4?n/100:4;
    for(int i=0;i<n;i++){uint64_t s=L[i].seed;layerField(&gen,s,64,f);L[i]=best(f,&Vk[0][0],NCAT);L[i].seed=s;}
    return n;
}
// examine n seeds (at least 64) starting from a 64-bit position; returns how many results were written
API(run) int run(uint32_t lo,uint32_t hi,int n){
    uint64_t base=((uint64_t)hi<<32)|lo;if(n>BATCH)n=BATCH;if(n<64)n=64;
    n=modern?runModern(base,n):runLayered(base,n);
    qsort(L,n,sizeof*L,cmp);
    for(int i=0;i<FINAL;i++)res[i]=fine(L[i]);
    return FINAL;
}
API(evalAt) void evalAt(uint32_t lo,uint32_t hi,int ox,int oz){Cand c={((uint64_t)hi<<32)|lo,0,ox,oz};res[0]=fine(c);}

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

// self-test: how many of 400 points differ from what cubiomes itself gives
API(check) int check(uint32_t lo,uint32_t hi){
    uint64_t s=((uint64_t)hi<<32)|lo;double X[20],Z[20];for(int i=0;i<20;i++){X[i]=i*137-900;Z[i]=i*101-1500;}
    static uint8_t o[400];biomesAt(s,X,20,Z,20,o,20);applySeed(&gen,DIM_OVERWORLD,s);int bad=0;
    for(int z=0;z<20;z++)for(int x=0;x<20;x++)bad+=o[z*20+x]!=catOf[sampleBiomeNoise(&gen.bn,NULL,X[x],0,Z[z],NULL,SAMPLE_NO_SHIFT|SAMPLE_NO_DEPTH)&255];return bad;}
