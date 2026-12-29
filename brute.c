// exhaustive search: min over subsets of size S of tr( (sum_{v in subset} Cv)^{-1} )
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define D 30
#define M 6
#define S 8
static double Cv[D][M*M], part[S+1][M*M], best; static int cur[S], arg[S];
static inline double trinv(const double *A){
    double L[M][M];
    for(int i=0;i<M;i++){ for(int j=0;j<=i;j++){ double s=A[i*M+j]; for(int k=0;k<j;k++) s-=L[i][k]*L[j][k];
        if(i==j){ if(s<=1e-300) return 1e300; L[i][i]=sqrt(s);} else L[i][j]=s/L[j][j]; } }
    double tr=0; // columns of L^{-1}
    for(int c=0;c<M;c++){ double x[M]; for(int i=c;i<M;i++){ double s=(i==c)?1.0:0.0; for(int k=c;k<i;k++) s-=L[i][k]*x[k]; x[i]=s/L[i][i]; tr+=x[i]*x[i]; } }
    return tr;
}
static void rec(int depth,int start){
    if(depth==S){ double t=trinv(part[S]); if(t<best){best=t; for(int i=0;i<S;i++)arg[i]=cur[i];} return; }
    for(int v=start; v<=D-(S-depth); v++){ for(int k=0;k<M*M;k++) part[depth+1][k]=part[depth][k]+Cv[v][k]; cur[depth]=v; rec(depth+1,v+1); }
}
int main(int argc,char**argv){ FILE*f=fopen(argv[1],"rb"); int a=atoi(argv[2]), b=atoi(argv[3]);
    for(int p=0;p<b;p++){ if(fread(Cv,sizeof(double),D*M*M,f)!=D*M*M) return 1; if(p<a) continue;
        best=1e300; for(int k=0;k<M*M;k++) part[0][k]=0; rec(0,0);
        printf("%d %.15g",p,best); for(int i=0;i<S;i++) printf(" %d",arg[i]); printf("\n"); fflush(stdout);} return 0; }
