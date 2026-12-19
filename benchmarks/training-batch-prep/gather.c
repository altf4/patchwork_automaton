/* Benchmark-only coalesced rollout reader and padded scatter.
 * The original Python code allocates/initializes outputs and constructs the
 * same sorted/coalesced read plan. This function reads those spans and copies
 * their records into the original shuffled rows without touching pad bytes.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_RANK 8

typedef struct {
    unsigned char *output;
    int64_t output_bytes, itemsize, rank, shape_column;
    int64_t target[MAX_RANK];
} Field;

typedef struct {
    int64_t calls, bytes, read_ns, copy_ns;
} Stats;

static int64_t ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* Spans are int64 rows: [start, end, first_identity, identity_count]. */
int gather_spans(int fd, int64_t file_size,
    const int64_t *offsets, const int64_t *shapes, int64_t record_count,
    int64_t field_count, int64_t shape_width,
    const int64_t *identities, int64_t identity_count,
    const int64_t *dest_offsets, const int64_t *dest_rows, int64_t output_rows,
    const int64_t *spans, int64_t span_count, const int64_t *selected,
    int64_t selected_count, const Field *fields, Stats *stats) {
    memset(stats, 0, sizeof(*stats));
    for (int64_t j = 0; j < selected_count; ++j) {
        int64_t si = selected[j];
        if (si < 0 || si >= span_count) return 1;
        const int64_t *span = spans + si * 4;
        int64_t start=span[0], end=span[1], first=span[2], count=span[3];
        if (start < 0 || end <= start || end > file_size || first < 0 || count < 1 ||
            first > identity_count || count > identity_count-first) return 2;
        size_t length=(size_t)(end-start);
        unsigned char *buffer=(unsigned char *)malloc(length);
        if (!buffer) return 3;
        int64_t t=ns();size_t done=0;
        while (done < length) {
            ssize_t n=pread(fd,buffer+done,length-done,(off_t)(start+(int64_t)done));
            stats->calls++;
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {free(buffer);return 4;}
            done+=(size_t)n;
        }
        stats->read_ns+=ns()-t;stats->bytes+=(int64_t)length;t=ns();
        for (int64_t z=first; z<first+count; ++z) {
            int64_t id=identities[z];
            if (id<0 || id>=record_count || dest_offsets[z]<0 ||
                dest_offsets[z+1]<dest_offsets[z] || dest_offsets[z+1]>output_rows) {
                free(buffer);return 5;
            }
            for (int64_t f=0; f<field_count; ++f) {
                const Field *desc=fields+f;
                if (desc->rank<1 || desc->rank>MAX_RANK || desc->itemsize<1 ||
                    desc->shape_column<0 || desc->shape_column+desc->rank>shape_width) {free(buffer);return 6;}
                const int64_t *shape=shapes+id*shape_width+desc->shape_column;
                int empty=0;int64_t bytes=desc->itemsize,row_bytes=desc->itemsize,outer=1;
                int64_t stride[MAX_RANK];
                for (int64_t d=desc->rank-1; d>=0; --d) {
                    if (shape[d]<0 || shape[d]>desc->target[d] || desc->target[d]<0) {free(buffer);return 7;}
                    if (!shape[d]) empty=1;
                    stride[d]=row_bytes;
                    if (desc->target[d] && row_bytes>INT64_MAX/desc->target[d]) {free(buffer);return 8;}
                    row_bytes*=desc->target[d];
                    if (shape[d] && bytes>INT64_MAX/shape[d]) {free(buffer);return 8;}
                    bytes*=shape[d];
                }
                if (empty) continue;
                for (int64_t d=0;d<desc->rank-1;++d) {
                    if (outer>INT64_MAX/shape[d]) {free(buffer);return 8;}
                    outer*=shape[d];
                }
                int64_t src=offsets[id*field_count+f]-start;
                if (src<0 || src>end-start || bytes>end-start-src) {free(buffer);return 9;}
                int64_t inner=shape[desc->rank-1]*desc->itemsize;
                for (int64_t q=dest_offsets[z];q<dest_offsets[z+1];++q) {
                    int64_t row=dest_rows[q];
                    if (row<0 || row>=output_rows || row_bytes>desc->output_bytes/(row+1)) {free(buffer);return 10;}
                    unsigned char *target=desc->output+row*row_bytes;
                    for (int64_t trow=0;trow<outer;++trow) {
                        int64_t rem=trow,dst=0;
                        for (int64_t d=desc->rank-2;d>=0;--d) {
                            dst+=(rem%shape[d])*stride[d];rem/=shape[d];
                        }
                        if (dst<0 || dst>row_bytes || inner>row_bytes-dst) {free(buffer);return 11;}
                        memcpy(target+dst,buffer+src+trow*inner,(size_t)inner);
                    }
                }
            }
        }
        stats->copy_ns+=ns()-t;free(buffer);
    }
    return 0;
}
