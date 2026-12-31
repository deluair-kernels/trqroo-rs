#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    size_t start, end;
    const double *value, *share, *power, *cap, *upper;
    double (*out)[6];
} Task;

static void *evaluate(void *data) {
    const Task *task = data;
    for (size_t start = task->start; start < task->end; start += 512) {
        size_t end = start + 512 < task->end ? start + 512 : task->end;
        double cutoff = 0.0;
        const double *binding = NULL;
        for (size_t i = start; i < end; ++i) {
            double v = task->value[i], s = task->share[i], t = task->power[i];
            double c = task->cap[i], upper = task->upper[i];
            if (i == start || s != task->share[i-1] || c != task->cap[i-1] ||
                t != task->power[i-1] || v != task->value[i-1]) {
                double inv = 1.0 / c;
                cutoff = fmax(1.0, 2.0 * inv / (s + sqrt(s*s + 4.0*(1.0-s)*inv)));
                binding = NULL;
            }
            double r = fmin(upper, cutoff);
            double *row = task->out[i];
            if (r == 1.0) {
                row[0] = 1.0;
                row[1] = v;
                memset(row+2,0,4*sizeof(double));
                continue;
            }
            if (r == cutoff && binding) {
                memcpy(row,binding,6*sizeof(double));
                continue;
            }
            double inv_r = 1.0/r;
            double delta = (r-1.0)*inv_r;
            double discount = s * delta;
            double index = 1.0 / (1.0-discount);
            double q = r == cutoff ? v*c : v*index*inv_r*inv_r;
            double inside = fmin(q,v*c);
            row[0] = r;
            row[1] = q;
            row[2] = v*t*(1.0-s)*delta*index;
            row[3] = inside*t*(r-1.0);
            row[4] = (t-1.0)*(q-v)+t*(upper-1.0)*(q-inside);
            row[5] = v*t/s * log1p(-discount);
            if (r == cutoff) binding = row;
        }
    }
    return NULL;
}

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}

int main(int argc,char **argv) {
    if (argc != 4) return 1;
    size_t workers = strtoul(argv[3],NULL,10);
    if (!workers || workers>64) return 1;
    FILE *f = fopen(argv[1],"rb");
    if (!f || fseek(f,0,SEEK_END)) return 1;
    long bytes = ftell(f);
    if (bytes<=0 || bytes%40) return 1;
    size_t n = bytes/40;
    rewind(f);
    double *v = malloc(5*n*sizeof(double));
    double (*out)[6] = malloc(n*sizeof(*out));
    if (!v || !out) return 1;
    for (size_t i=0;i<n;++i) {
        double x[5];
        if (fread(x,sizeof(double),5,f)!=5) return 1;
        v[i]=x[0];
        v[n+i]=x[0]*x[2]/x[1];
        v[2*n+i]=x[2];
        v[3*n+i]=x[3];
        v[4*n+i]=1.0+x[4]/x[2];
    }
    fclose(f);
    pthread_t ids[64];
    Task tasks[64];
    size_t chunk=(n+workers-1)/workers;
    for (size_t j=0;j<workers;++j) {
        size_t end=(j+1)*chunk;
        tasks[j]=(Task){j*chunk,end<n?end:n,v,v+n,v+2*n,v+3*n,v+4*n,out};
    }
    for (int run=0;run<10;++run) {
        uint64_t start=now();
        if (workers==1) evaluate(tasks);
        else {
            for (size_t j=0;j<workers;++j)
                if (pthread_create(&ids[j],NULL,evaluate,&tasks[j])) return 1;
            for (size_t j=0;j<workers;++j)
                if (pthread_join(ids[j],NULL)) return 1;
        }
        uint64_t elapsed=now()-start;
        if (run) printf("%llu\n",(unsigned long long)elapsed);
    }
    f=fopen(argv[2],"wb");
    if (!f || fwrite(out,sizeof(*out),n,f)!=n || fclose(f)) return 1;
    free(out);
    free(v);
    return 0;
}
