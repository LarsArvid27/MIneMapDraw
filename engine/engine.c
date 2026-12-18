// Seed search engine: staged matching of a painted map against Minecraft worlds.
// Built on cubiomes (MIT, Cubitect and contributors).
#include "generator.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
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
static BiomeNoise bC, bT, bH;
static uint8_t target[G*G];
static float wcat[NCAT];
static float tab[NBIN][NCAT], tabC[NC][NCAT], tabT[NT][NCAT], tabH[NH][NCAT];
static float Vb[CG*CG][NBIN], V1[CG*CG][NC], Vk[CG*CG][NCAT];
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
static inline double cs(const BiomeNoise*b,int np,double x,double z){return sampleDoublePerlin(&b->climate[np],x,0,z);}
static uint64_t mix(uint64_t z){z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}
static void initC(uint64_t s){setClimateParaSeed(&bC,s,0,NP_CONTINENTALNESS,6);}

API(setup) void setup(int mc){
    cats();credits();MC=mc;modern=mc>MC_1_17;
    setupGenerator(&gen,mc,modern?0:FORCE_OCEAN_VARIANTS);
    setupGenerator(&genL,mc,0);
    if(!modern)return;
    initBiomeNoise(&bC,mc);initBiomeNoise(&bT,mc);initBiomeNoise(&bH,mc);
    // learn what each climate bin usually turns into for this version
    static float n[NBIN][NCAT],c1[NC][NCAT],t1[NT][NCAT],h1[NH][NCAT];
    memset(n,0,sizeof n);memset(c1,0,sizeof c1);memset(t1,0,sizeof t1);memset(h1,0,sizeof h1);
    uint64_t r=12345;
    for(int s=0;s<500;s++){
        uint64_t sd=mix(r+=0x9e3779b97f4a7c15ull);
        applySeed(&gen,DIM_OVERWORLD,sd);initC(sd);
        for(int i=0;i<150;i++){
            uint64_t q=mix(r+=0x9e3779b97f4a7c15ull);
            int x=(int)(q&0x3fff)-8192,z=(int)(q>>32&0x3fff)-8192; int64_t np[6];
            int a=catOf[sampleBiomeNoise(&gen.bn,np,x,0,z,NULL,SAMPLE_NO_SHIFT|SAMPLE_NO_DEPTH)&255];
            int c=binC(cs(&bC,NP_CONTINENTALNESS,x,z)),t=binT(np[0]/1e4),h=binH(np[1]/1e4);
            n[(c*NT+t)*NH+h][a]++;c1[c][a]++;t1[t][a]++;h1[h][a]++;
        }
    }
#define EXPECT(T,N,K,PR) for(int b=0;b<K;b++){float tot=0;for(int a=0;a<NCAT;a++)tot+=N[b][a];\
    for(int p=0;p<NCAT;p++){float v=0;for(int a=0;a<NCAT;a++)v+=N[b][a]*cred[p][a];T[b][p]=tot>0?(v+4*(PR))/(tot+4):(PR);}}
    EXPECT(tabC,c1,NC,.3f) EXPECT(tabT,t1,NT,.3f) EXPECT(tabH,h1,NH,.3f)
    EXPECT(tab,n,NBIN,tabC[b/(NT*NH)][p])
}

API(setTarget) int setTarget(int width,int margin){
    memcpy(target,tbuf,G*G);W=width;M=margin>MAXM?MAXM:margin;
    int n[NCAT]={0},tot=0;
    for(int i=0;i<G*G;i++){if(target[i]>=RIVER)target[i]=0;n[target[i]]++;}
    float sum=0;
    for(int c=1;c<NCAT;c++)if(n[c]){wcat[c]=1/sqrtf(n[c]);sum+=n[c]*wcat[c];tot+=n[c];}else wcat[c]=0;
    wcat[0]=0;if(!tot)return 0;
    for(int c=1;c<NCAT;c++)wcat[c]/=sum;
    memset(Vb,0,sizeof Vb);memset(V1,0,sizeof V1);memset(Vk,0,sizeof Vk);memset(Vf,0,sizeof Vf);memset(act,0,sizeof act);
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
        if(modern){for(int b=0;b<NBIN;b++)Vb[i][b]+=w*tab[b][c];
        if(order1==0)for(int b=0;b<NC;b++)V1[i][b]+=w*tabC[b][c];
        if(order1==1)for(int b=0;b<NT;b++)V1[i][b]+=w*tabT[b][c];
        if(order1==2)for(int b=0;b<NH;b++)V1[i][b]+=w*tabH[b][c];}
        for(int a=0;a<NCAT;a++){Vk[i][a]+=w*cred[c][a];Vf[f][a]+=w*cred[c][a];}
    }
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
    if(modern)applySeed(&gen,DIM_OVERWORLD,c.seed);
    int*b=0;Range r;
#define FX(i,c0) ((int)floor(c0+((i)-P-FG/2+.5)*st))
    if(!modern){applySeed(&gen,DIM_OVERWORLD,c.seed);b=layer(&gen,st>=48?64:16,FX(0,cx),FX(0,cz),FX(S-1,cx),FX(S-1,cz),&r);}
    uint64_t dat=0;
    for(int z=P-K;z<S-P+K;z++)for(int x=P-K;x<S-P+K;x++){int X=FX(x,cx),Z=FX(z,cz);
        f[z*S+x]=catOf[(modern?sampleBiomeNoise(&gen.bn,NULL,X>>2,0,Z>>2,&dat,SAMPLE_NO_SHIFT|SAMPLE_NO_DEPTH):lget(b,&r,X,Z))&255];}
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

#define BATCH 2048
static Cand L[BATCH];
static int D1=14,D2=100,D3=2; // how many seeds survive each round
API(tune) void tune(int a,int b,int c){D1=a;D2=b;D3=c;}
// examine n seeds starting from a 64-bit position; returns how many results were written
API(run) int run(uint32_t lo,uint32_t hi,int n){
    static uint8_t f[CS*CS];int S=CG+2*M;
    uint64_t base=((uint64_t)hi<<32)|lo;if(n>BATCH)n=BATCH;
    for(int i=0;i<n;i++){
        uint64_t s=mix(base+(uint64_t)i*0x9e3779b97f4a7c15ull);
        if(modern){
            BiomeNoise*b=order1==0?&bC:order1==1?&bT:&bH;int np=order1==0?NP_CONTINENTALNESS:order1==1?NP_TEMPERATURE:NP_HUMIDITY;
            if(order1==0)initC(s);else setClimateParaSeed(b,s,0,np,-1);
            for(int z=0;z<S;z++)for(int x=0;x<S;x++){
                if(!M&&!act[z*S+x]){f[z*S+x]=0;continue;}
                double v=cs(b,np,cpos(x),cpos(z));f[z*S+x]=order1==0?binC(v):order1==1?binT(v):binH(v);}
            L[i]=best(f,&V1[0][0],NC);
        }else{layerField(&genL,s,W>=2048?256:64,f);L[i]=best(f,&Vk[0][0],NCAT);}
        L[i].seed=s;
    }
    qsort(L,n,sizeof*L,cmp);
    int k1=modern?n/D1:n/60,k2=n/D2>4?n/D2:4,k3=D3;if(k1<k2)k1=k2;
    if(modern){
        if(k1>n)k1=n;
        for(int i=0;i<k1;i++){uint64_t s=L[i].seed;
            initC(s);setClimateParaSeed(&bT,s,0,NP_TEMPERATURE,-1);setClimateParaSeed(&bH,s,0,NP_HUMIDITY,-1);
            for(int z=0;z<S;z++)for(int x=0;x<S;x++){int X=cpos(x),Z=cpos(z);
                if(!M&&!act[z*S+x]){f[z*S+x]=0;continue;}
                f[z*S+x]=(binC(cs(&bC,NP_CONTINENTALNESS,X,Z))*NT+binT(cs(&bT,NP_TEMPERATURE,X,Z)))*NH+binH(cs(&bH,NP_HUMIDITY,X,Z));}
            L[i]=best(f,&Vb[0][0],NBIN);L[i].seed=s;}
        qsort(L,k1,sizeof*L,cmp);
    }
    if(k2>n)k2=n;
    for(int i=0;i<k2;i++){uint64_t s=L[i].seed;Cand c0=L[i];
        if(modern){applySeed(&gen,DIM_OVERWORLD,s);uint64_t d=0;
            float sc=0; // at the offset already found
            for(int z=0;z<CG;z++)for(int x=0;x<CG;x++)if(act[z*CG+x]){
                int a=catOf[sampleBiomeNoise(&gen.bn,NULL,cpos(x+M+c0.ox),0,cpos(z+M+c0.oz),&d,SAMPLE_NO_SHIFT|SAMPLE_NO_DEPTH)&255];
                sc+=Vk[z*CG+x][a];}
            L[i].s=sc;
        }else{layerField(&gen,s,64,f);L[i]=best(f,&Vk[0][0],NCAT);L[i].seed=s;}
    }
    qsort(L,k2,sizeof*L,cmp);
    if(k3>k2)k3=k2;
    for(int i=0;i<k3;i++)res[i]=fine(L[i]);
    return k3;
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
