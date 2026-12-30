/*
 * iris_xe_benchmark.c
 *
 * Real hardware-accelerated OpenGL 4.60 Core + EGL/GBM GPU shader & compute
 * benchmark running on Intel TigerLake-LP GT2 [Iris Xe Graphics] (/dev/dri/renderD128).
 *
 * Zero X11 dependency (pure headless DRM/GBM + surfaceless EGL 1.5), zero extra
 * -dev header dependency (loads libgbm.so.1, libEGL.so.1, libGL.so.1 via dlopen),
 * and links directly against freestanding C99 ../c99/fsmgdos_nvdi_metacog.c for
 * exact 0-LSB CPU-vs-GPU parity and apples-to-apples timing.
 *
 * Constitutional invariants:
 *   advisory_only=True, clinical_action_authorized=False, cure_claim=False,
 *   wet_lab_validation_required=True, sentience_claimed=False,
 *   zoe_clone_claimed=False, l5_agi_qualified=False.
 */

#define _POSIX_C_SOURCE 200809L

#include "../c99/fsmgdos_nvdi_metacog.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* --- Minimal EGL / GL 4.60 Core Types & Constants --- */
typedef unsigned int GLenum;
typedef unsigned char GLboolean;
typedef unsigned int GLbitfield;
typedef int GLint;
typedef unsigned int GLuint;
typedef int GLsizei;
typedef float GLfloat;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;
typedef uint64_t GLuint64;
typedef char GLchar;

typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef int32_t EGLint;

#define EGL_FALSE 0u
#define EGL_NONE 0x3038
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2u
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define EGL_PLATFORM_GBM_KHR 0x31D7u
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NO_CONTEXT ((EGLContext)0)

#define GL_FALSE 0
#define GL_TRUE 1
#define GL_NO_ERROR 0u
#define GL_VENDOR 0x1F00u
#define GL_RENDERER 0x1F01u
#define GL_VERSION 0x1F02u
#define GL_EXTENSIONS 0x1F03u
#define GL_SHADING_LANGUAGE_VERSION 0x8B8Cu
#define GL_NUM_EXTENSIONS 0x821Du
#define GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS 0x90EBu
#define GL_MAX_COMPUTE_SHARED_MEMORY_SIZE 0x8262u
#define GL_SUBGROUP_SIZE_KHR 0x9532u

#define GL_COLOR_BUFFER_BIT 0x00004000u
#define GL_DEPTH_BUFFER_BIT 0x00000100u
#define GL_STENCIL_BUFFER_BIT 0x00000400u
#define GL_TRIANGLES 0x0004u
#define GL_TRIANGLE_STRIP 0x0005u
#define GL_FLOAT 0x1406u
#define GL_RED 0x1903u
#define GL_R32F 0x822Eu
#define GL_DEPTH24_STENCIL8 0x88F0u
#define GL_TEXTURE_2D 0x0DE1u
#define GL_TEXTURE_MIN_FILTER 0x2801u
#define GL_TEXTURE_MAG_FILTER 0x2800u
#define GL_NEAREST 0x2600
#define GL_FRAMEBUFFER 0x8D40u
#define GL_RENDERBUFFER 0x8D41u
#define GL_COLOR_ATTACHMENT0 0x8CE0u
#define GL_DEPTH_STENCIL_ATTACHMENT 0x821Au
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5u

#define GL_DEPTH_TEST 0x0B71u
#define GL_STENCIL_TEST 0x0B90u
#define GL_LESS 0x0201u
#define GL_NOTEQUAL 0x0205u
#define GL_ALWAYS 0x0207u
#define GL_KEEP 0x1E00u
#define GL_INVERT 0x150Au
#define GL_CONSERVATIVE_RASTERIZATION_INTEL 0x83FEu

#define GL_VERTEX_SHADER 0x8B31u
#define GL_FRAGMENT_SHADER 0x8B30u
#define GL_COMPUTE_SHADER 0x91B9u
#define GL_COMPILE_STATUS 0x8B81u
#define GL_LINK_STATUS 0x8B82u

#define GL_SHADER_STORAGE_BUFFER 0x90D2u
#define GL_DISPATCH_INDIRECT_BUFFER 0x90EEu
#define GL_STATIC_DRAW 0x88E4u
#define GL_DYNAMIC_DRAW 0x88E8u
#define GL_DYNAMIC_COPY 0x88EAu
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000u
#define GL_COMMAND_BARRIER_BIT 0x00000040u
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200u

#define GL_TIME_ELAPSED 0x88BFu
#define GL_TIMESTAMP 0x8E28u
#define GL_QUERY_RESULT 0x8866u
#define GL_FRAGMENT_SHADER_INVOCATIONS_ARB 0x82F4u

/* --- Dynamic Function Table --- */
typedef void *(*pfn_gbm_create_device)(int);
typedef void (*pfn_gbm_device_destroy)(void *);

typedef void *(*pfn_eglGetProcAddress)(const char *);
typedef EGLDisplay (*pfn_eglGetPlatformDisplayEXT)(EGLenum, void *, const EGLint *);
typedef EGLBoolean (*pfn_eglInitialize)(EGLDisplay, EGLint *, EGLint *);
typedef EGLBoolean (*pfn_eglBindAPI)(EGLenum);
typedef EGLBoolean (*pfn_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
typedef EGLContext (*pfn_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
typedef EGLBoolean (*pfn_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
typedef EGLBoolean (*pfn_eglDestroyContext)(EGLDisplay, EGLContext);
typedef EGLBoolean (*pfn_eglTerminate)(EGLDisplay);

typedef struct {
    const unsigned char *(*GetString)(GLenum);
    const unsigned char *(*GetStringi)(GLenum, GLuint);
    void (*GetIntegerv)(GLenum, GLint *);
    GLenum (*GetError)(void);
    void (*Viewport)(GLint, GLint, GLsizei, GLsizei);
    void (*ClearColor)(GLfloat, GLfloat, GLfloat, GLfloat);
    void (*ClearDepth)(double);
    void (*ClearStencil)(GLint);
    void (*Clear)(GLbitfield);
    void (*Enable)(GLenum);
    void (*Disable)(GLenum);
    void (*DepthFunc)(GLenum);
    void (*DepthMask)(GLboolean);
    void (*ColorMask)(GLboolean, GLboolean, GLboolean, GLboolean);
    void (*StencilFunc)(GLenum, GLint, GLuint);
    void (*StencilOp)(GLenum, GLenum, GLenum);
    void (*StencilMask)(GLuint);
    void (*Finish)(void);
    void (*DrawArrays)(GLenum, GLint, GLsizei);
    void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);

    void (*GenVertexArrays)(GLsizei, GLuint *);
    void (*BindVertexArray)(GLuint);
    void (*DeleteVertexArrays)(GLsizei, const GLuint *);

    void (*GenTextures)(GLsizei, GLuint *);
    void (*BindTexture)(GLenum, GLuint);
    void (*TexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
    void (*TexParameteri)(GLenum, GLenum, GLint);
    void (*DeleteTextures)(GLsizei, const GLuint *);

    void (*GenFramebuffers)(GLsizei, GLuint *);
    void (*BindFramebuffer)(GLenum, GLuint);
    void (*FramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint);
    void (*FramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint);
    GLenum (*CheckFramebufferStatus)(GLenum);
    void (*DeleteFramebuffers)(GLsizei, const GLuint *);

    void (*GenRenderbuffers)(GLsizei, GLuint *);
    void (*BindRenderbuffer)(GLenum, GLuint);
    void (*RenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei);
    void (*DeleteRenderbuffers)(GLsizei, const GLuint *);

    GLuint (*CreateShader)(GLenum);
    void (*ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
    void (*CompileShader)(GLuint);
    void (*GetShaderiv)(GLuint, GLenum, GLint *);
    void (*GetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
    void (*DeleteShader)(GLuint);

    GLuint (*CreateProgram)(void);
    void (*AttachShader)(GLuint, GLuint);
    void (*LinkProgram)(GLuint);
    void (*GetProgramiv)(GLuint, GLenum, GLint *);
    void (*GetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
    void (*UseProgram)(GLuint);
    void (*DeleteProgram)(GLuint);

    GLint (*GetUniformLocation)(GLuint, const GLchar *);
    void (*Uniform1i)(GLint, GLint);
    void (*Uniform1ui)(GLint, GLuint);
    void (*Uniform1f)(GLint, GLfloat);
    void (*Uniform2f)(GLint, GLfloat, GLfloat);
    void (*UniformMatrix3fv)(GLint, GLsizei, GLboolean, const GLfloat *);

    void (*GenBuffers)(GLsizei, GLuint *);
    void (*BindBuffer)(GLenum, GLuint);
    void (*BindBufferBase)(GLenum, GLuint, GLuint);
    void (*BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
    void (*BufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *);
    void (*GetBufferSubData)(GLenum, GLintptr, GLsizeiptr, void *);
    void (*DeleteBuffers)(GLsizei, const GLuint *);

    void (*DispatchCompute)(GLuint, GLuint, GLuint);
    void (*DispatchComputeIndirect)(GLintptr);
    void (*MemoryBarrier)(GLbitfield);

    void (*GenQueries)(GLsizei, GLuint *);
    void (*BeginQuery)(GLenum, GLuint);
    void (*EndQuery)(GLenum);
    void (*QueryCounter)(GLuint, GLenum);
    void (*GetQueryObjectui64v)(GLuint, GLenum, GLuint64 *);
    void (*DeleteQueries)(GLsizei, const GLuint *);
} gl_api_t;

static gl_api_t gl;

static void *load_gl_proc(pfn_eglGetProcAddress get_proc, void *libgl, const char *name) {
    void *p = get_proc(name);
    if (!p) {
        p = dlsym(libgl, name);
    }
    if (!p) {
        fprintf(stderr, "FATAL: Missing OpenGL symbol: %s\n", name);
        exit(2);
    }
    return p;
}

#define LOAD_GL(field, name) do { \
    void *sym_ = load_gl_proc(eglGetProcAddress, libgl, name); \
    memcpy(&gl.field, &sym_, sizeof(sym_)); \
} while (0)

static void load_all_gl(pfn_eglGetProcAddress eglGetProcAddress, void *libgl) {
    LOAD_GL(GetString, "glGetString");
    LOAD_GL(GetStringi, "glGetStringi");
    LOAD_GL(GetIntegerv, "glGetIntegerv");
    LOAD_GL(GetError, "glGetError");
    LOAD_GL(Viewport, "glViewport");
    LOAD_GL(ClearColor, "glClearColor");
    LOAD_GL(ClearDepth, "glClearDepth");
    LOAD_GL(ClearStencil, "glClearStencil");
    LOAD_GL(Clear, "glClear");
    LOAD_GL(Enable, "glEnable");
    LOAD_GL(Disable, "glDisable");
    LOAD_GL(DepthFunc, "glDepthFunc");
    LOAD_GL(DepthMask, "glDepthMask");
    LOAD_GL(ColorMask, "glColorMask");
    LOAD_GL(StencilFunc, "glStencilFunc");
    LOAD_GL(StencilOp, "glStencilOp");
    LOAD_GL(StencilMask, "glStencilMask");
    LOAD_GL(Finish, "glFinish");
    LOAD_GL(DrawArrays, "glDrawArrays");
    LOAD_GL(ReadPixels, "glReadPixels");

    LOAD_GL(GenVertexArrays, "glGenVertexArrays");
    LOAD_GL(BindVertexArray, "glBindVertexArray");
    LOAD_GL(DeleteVertexArrays, "glDeleteVertexArrays");

    LOAD_GL(GenTextures, "glGenTextures");
    LOAD_GL(BindTexture, "glBindTexture");
    LOAD_GL(TexImage2D, "glTexImage2D");
    LOAD_GL(TexParameteri, "glTexParameteri");
    LOAD_GL(DeleteTextures, "glDeleteTextures");

    LOAD_GL(GenFramebuffers, "glGenFramebuffers");
    LOAD_GL(BindFramebuffer, "glBindFramebuffer");
    LOAD_GL(FramebufferTexture2D, "glFramebufferTexture2D");
    LOAD_GL(FramebufferRenderbuffer, "glFramebufferRenderbuffer");
    LOAD_GL(CheckFramebufferStatus, "glCheckFramebufferStatus");
    LOAD_GL(DeleteFramebuffers, "glDeleteFramebuffers");

    LOAD_GL(GenRenderbuffers, "glGenRenderbuffers");
    LOAD_GL(BindRenderbuffer, "glBindRenderbuffer");
    LOAD_GL(RenderbufferStorage, "glRenderbufferStorage");
    LOAD_GL(DeleteRenderbuffers, "glDeleteRenderbuffers");

    LOAD_GL(CreateShader, "glCreateShader");
    LOAD_GL(ShaderSource, "glShaderSource");
    LOAD_GL(CompileShader, "glCompileShader");
    LOAD_GL(GetShaderiv, "glGetShaderiv");
    LOAD_GL(GetShaderInfoLog, "glGetShaderInfoLog");
    LOAD_GL(DeleteShader, "glDeleteShader");

    LOAD_GL(CreateProgram, "glCreateProgram");
    LOAD_GL(AttachShader, "glAttachShader");
    LOAD_GL(LinkProgram, "glLinkProgram");
    LOAD_GL(GetProgramiv, "glGetProgramiv");
    LOAD_GL(GetProgramInfoLog, "glGetProgramInfoLog");
    LOAD_GL(UseProgram, "glUseProgram");
    LOAD_GL(DeleteProgram, "glDeleteProgram");

    LOAD_GL(GetUniformLocation, "glGetUniformLocation");
    LOAD_GL(Uniform1i, "glUniform1i");
    LOAD_GL(Uniform1ui, "glUniform1ui");
    LOAD_GL(Uniform1f, "glUniform1f");
    LOAD_GL(Uniform2f, "glUniform2f");
    LOAD_GL(UniformMatrix3fv, "glUniformMatrix3fv");

    LOAD_GL(GenBuffers, "glGenBuffers");
    LOAD_GL(BindBuffer, "glBindBuffer");
    LOAD_GL(BindBufferBase, "glBindBufferBase");
    LOAD_GL(BufferData, "glBufferData");
    LOAD_GL(BufferSubData, "glBufferSubData");
    LOAD_GL(GetBufferSubData, "glGetBufferSubData");
    LOAD_GL(DeleteBuffers, "glDeleteBuffers");

    LOAD_GL(DispatchCompute, "glDispatchCompute");
    LOAD_GL(DispatchComputeIndirect, "glDispatchComputeIndirect");
    LOAD_GL(MemoryBarrier, "glMemoryBarrier");

    LOAD_GL(GenQueries, "glGenQueries");
    LOAD_GL(BeginQuery, "glBeginQuery");
    LOAD_GL(EndQuery, "glEndQuery");
    LOAD_GL(QueryCounter, "glQueryCounter");
    LOAD_GL(GetQueryObjectui64v, "glGetQueryObjectui64v");
    LOAD_GL(DeleteQueries, "glDeleteQueries");
}

/* --- Shader & File Utilities --- */
static char *read_text_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "FATAL: Cannot open shader file %s: %s\n", path, strerror(errno));
        exit(3);
    }
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)len + 1u);
    if (!buf) {
        fprintf(stderr, "FATAL: Out of memory reading %s\n", path);
        exit(3);
    }
    size_t got = fread(buf, 1u, (size_t)len, fp);
    buf[got] = '\0';
    fclose(fp);
    return buf;
}

static GLuint compile_shader(GLenum type, const char *path) {
    char *src = read_text_file(path);
    GLuint sh = gl.CreateShader(type);
    const GLchar *csrc = src;
    gl.ShaderSource(sh, 1, &csrc, NULL);
    gl.CompileShader(sh);
    GLint ok = 0;
    gl.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        gl.GetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "FATAL: Shader compile failed (%s):\n%s\n", path, log);
        exit(4);
    }
    free(src);
    return sh;
}

static GLuint link_vf_program(const char *vert_path, const char *frag_path) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vert_path);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, frag_path);
    GLuint prog = gl.CreateProgram();
    gl.AttachShader(prog, vs);
    gl.AttachShader(prog, fs);
    gl.LinkProgram(prog);
    GLint ok = 0;
    gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        gl.GetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FATAL: Program link failed (%s + %s):\n%s\n", vert_path, frag_path, log);
        exit(4);
    }
    gl.DeleteShader(vs);
    gl.DeleteShader(fs);
    return prog;
}

static GLuint link_compute_program(const char *comp_path) {
    GLuint cs = compile_shader(GL_COMPUTE_SHADER, comp_path);
    GLuint prog = gl.CreateProgram();
    gl.AttachShader(prog, cs);
    gl.LinkProgram(prog);
    GLint ok = 0;
    gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        gl.GetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FATAL: Compute link failed (%s):\n%s\n", comp_path, log);
        exit(4);
    }
    gl.DeleteShader(cs);
    return prog;
}

/* --- FBO Helper (R32F Color + DEPTH24_STENCIL8) --- */
typedef struct {
    GLuint fbo;
    GLuint tex;
    GLuint rbo;
    int width;
    int height;
} fbo_r32f_t;

static fbo_r32f_t create_fbo_r32f(int width, int height) {
    fbo_r32f_t f = {0, 0, 0, width, height};
    gl.GenFramebuffers(1, &f.fbo);
    gl.BindFramebuffer(GL_FRAMEBUFFER, f.fbo);

    gl.GenTextures(1, &f.tex);
    gl.BindTexture(GL_TEXTURE_2D, f.tex);
    gl.TexImage2D(GL_TEXTURE_2D, 0, (GLint)GL_R32F, width, height, 0, GL_RED, GL_FLOAT, NULL);
    gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, f.tex, 0);

    gl.GenRenderbuffers(1, &f.rbo);
    gl.BindRenderbuffer(GL_RENDERBUFFER, f.rbo);
    gl.RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width, height);
    gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, f.rbo);

    GLenum status = gl.CheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FATAL: FBO %dx%d incomplete: 0x%x\n", width, height, status);
        exit(5);
    }
    return f;
}

static void destroy_fbo_r32f(fbo_r32f_t *f) {
    gl.DeleteRenderbuffers(1, &f->rbo);
    gl.DeleteTextures(1, &f->tex);
    gl.DeleteFramebuffers(1, &f->fbo);
}

static void save_float_dump(const char *path, const float *buf, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "FATAL: Cannot write dump %s: %s\n", path, strerror(errno));
        exit(6);
    }
    fwrite(buf, sizeof(float), n, fp);
    fclose(fp);
}

/* --- Stats Helpers --- */
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double median_ms(double *vals, int n) {
    double tmp[128];
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    if ((n % 2) == 0) {
        return 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    }
    return tmp[n / 2];
}

static double mean_ms(const double *vals, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += vals[i];
    return s / (double)n;
}

static double min_ms(const double *vals, int n) {
    double m = vals[0];
    for (int i = 1; i < n; ++i) if (vals[i] < m) m = vals[i];
    return m;
}

static double time_draw_quad_ms(int warmup, int runs) {
    double samples[128];
    GLuint qs[128];
    gl.GenQueries(runs, qs);
    for (int r = 0; r < warmup; ++r) {
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    for (int r = 0; r < runs; ++r) {
        gl.BeginQuery(GL_TIME_ELAPSED, qs[r]);
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        gl.EndQuery(GL_TIME_ELAPSED);
    }
    gl.Finish();
    for (int r = 0; r < runs; ++r) {
        GLuint64 ns = 0;
        gl.GetQueryObjectui64v(qs[r], GL_QUERY_RESULT, &ns);
        samples[r] = (double)ns / 1e6;
    }
    gl.DeleteQueries(runs, qs);
    return median_ms(samples, runs);
}

static double now_ns_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* --- Geometry & Loop-Blinn Cubic KLM Solver --- */
typedef struct {
    float p0x, p0y;
    float p1x, p1y;
    float p2x, p2y;
    float pad0, pad1;
} gpu_quad_curve_t;

static void build_subdivided_arch_curves(
    double x0, double y0, double x1, double y1, double x2, double y2,
    int n_arch_segs, int n_base_segs, gpu_quad_curve_t *out
) {
    /* Exact de Casteljau subdivision of quadratic Bezier (p0, p1, p2) + base chord */
    int idx = 0;
    for (int i = 0; i < n_arch_segs; ++i) {
        double t0 = (double)i / (double)n_arch_segs;
        double t1 = (double)(i + 1) / (double)n_arch_segs;
        double dt = t1 - t0;
        double u0 = 1.0 - t0;
        double u1 = 1.0 - t1;
        double q0x = u0 * u0 * x0 + 2.0 * u0 * t0 * x1 + t0 * t0 * x2;
        double q0y = u0 * u0 * y0 + 2.0 * u0 * t0 * y1 + t0 * t0 * y2;
        double q2x = u1 * u1 * x0 + 2.0 * u1 * t1 * x1 + t1 * t1 * x2;
        double q2y = u1 * u1 * y0 + 2.0 * u1 * t1 * y1 + t1 * t1 * y2;
        double d0x = 2.0 * ((1.0 - t0) * (x1 - x0) + t0 * (x2 - x1));
        double d0y = 2.0 * ((1.0 - t0) * (y1 - y0) + t0 * (y2 - y1));
        double q1x = q0x + 0.5 * dt * d0x;
        double q1y = q0y + 0.5 * dt * d0y;
        out[idx].p0x = (float)q0x; out[idx].p0y = (float)q0y;
        out[idx].p1x = (float)q1x; out[idx].p1y = (float)q1y;
        out[idx].p2x = (float)q2x; out[idx].p2y = (float)q2y;
        out[idx].pad0 = 0.0f; out[idx].pad1 = 0.0f;
        idx++;
    }
    for (int i = 0; i < n_base_segs; ++i) {
        double t0 = (double)i / (double)n_base_segs;
        double t1 = (double)(i + 1) / (double)n_base_segs;
        double q0x = x2 + t0 * (x0 - x2);
        double q0y = y2 + t0 * (y0 - y2);
        double q2x = x2 + t1 * (x0 - x2);
        double q2y = y2 + t1 * (y0 - y2);
        out[idx].p0x = (float)q0x; out[idx].p0y = (float)q0y;
        out[idx].p1x = (float)(0.5 * (q0x + q2x));
        out[idx].p1y = (float)(0.5 * (q0y + q2y));
        out[idx].p2x = (float)q2x; out[idx].p2y = (float)q2y;
        out[idx].pad0 = 0.0f; out[idx].pad1 = 0.0f;
        idx++;
    }
}

static void build_m_glyph_contour(double scale, double ox, double oy, gpu_quad_curve_t *out) {
    /* Exact 12-edge closed non-overlapping contour of FSMGDOS p. 3 'm' glyph */
    static const double pts[12][2] = {
        {2.0,  2.0}, {4.0,  2.0}, {4.0, 10.0}, {6.25, 10.0},
        {6.25, 2.0}, {7.75, 2.0}, {7.75, 10.0}, {10.0, 10.0},
        {10.0, 2.0}, {12.0, 2.0}, {12.0, 11.5}, {2.0, 11.5}
    };
    for (int i = 0; i < 12; ++i) {
        int j = (i + 1) % 12;
        double x0 = ox + scale * pts[i][0];
        double y0 = oy + scale * pts[i][1];
        double x2 = ox + scale * pts[j][0];
        double y2 = oy + scale * pts[j][1];
        out[i].p0x = (float)x0; out[i].p0y = (float)y0;
        out[i].p1x = (float)(0.5 * (x0 + x2));
        out[i].p1y = (float)(0.5 * (y0 + y2));
        out[i].p2x = (float)x2; out[i].p2y = (float)y2;
        out[i].pad0 = 0.0f; out[i].pad1 = 0.0f;
    }
}

/* Compute exact column-major 3x3 affine matrix mapping (x, y, 1) -> (k, l, m)
 * for FSMGDOS conic-to-cubic quarter circle (Loop class, Theorem 1 & 4). */
static void compute_fsmgdos_qcircle_klm_mat3(
    double ox, double oy, double radius, float col_major_mat3[9], float *out_sign
) {
    vec2d_t p0 = {ox + radius, oy};
    vec2d_t pt = {ox + radius, oy + radius};
    vec2d_t p2 = {ox, oy + radius};
    cubic_bezier_t cb;
    if (!fsm_conic_to_cubic(p0, pt, p2, 0.5, &cb)) {
        fprintf(stderr, "FATAL: fsm_conic_to_cubic failed\n");
        exit(7);
    }
    double v[4][3] = {
        {cb.p0.x, cb.p0.y, 1.0},
        {cb.c1.x, cb.c1.y, 1.0},
        {cb.c2.x, cb.c2.y, 1.0},
        {cb.p3.x, cb.p3.y, 1.0}
    };
    /* 3x3 determinants a1 = v0.(v3 x v2), a2 = v1.(v0 x v3), a3 = v2.(v1 x v0) */
    double a1 = v[0][0]*(v[3][1]*v[2][2] - v[3][2]*v[2][1])
              + v[0][1]*(v[3][2]*v[2][0] - v[3][0]*v[2][2])
              + v[0][2]*(v[3][0]*v[2][1] - v[3][1]*v[2][0]);
    double a2 = v[1][0]*(v[0][1]*v[3][2] - v[0][2]*v[3][1])
              + v[1][1]*(v[0][2]*v[3][0] - v[0][0]*v[3][2])
              + v[1][2]*(v[0][0]*v[3][1] - v[0][1]*v[3][0]);
    double a3 = v[2][0]*(v[1][1]*v[0][2] - v[1][2]*v[0][1])
              + v[2][1]*(v[1][2]*v[0][0] - v[1][0]*v[0][2])
              + v[2][2]*(v[1][0]*v[0][1] - v[1][1]*v[0][0]);

    double d1 = a1 - 2.0 * a2 + 3.0 * a3;
    double d2 = -a2 + 3.0 * a3;
    double d3 = 3.0 * a3;
    double discr = 3.0 * d2 * d2 - 4.0 * d1 * d3;
    double s = sqrt(-discr);

    double td = d2 + s, sd = 2.0 * d1;
    double nd = hypot(td, sd); td /= nd; sd /= nd;
    double te = d2 - s, se = 2.0 * d1;
    double ne = hypot(te, se); te /= ne; se /= ne;

    /* Power-basis coefficients of k=(td-sd*t)(te-se*t), l=(td-sd*t)^2(te-se*t), m=(td-sd*t)(te-se*t)^2 */
    double fk[4] = {td * te, -(sd * te + td * se), sd * se, 0.0};
    double fl[4] = {
        td * td * te,
        -(2.0 * td * sd * te + td * td * se),
        sd * sd * te + 2.0 * td * sd * se,
        -sd * sd * se
    };
    double fm[4] = {
        td * te * te,
        -(sd * te * te + 2.0 * td * te * se),
        2.0 * sd * te * se + td * se * se,
        -sd * se * se
    };

    /* Convert power basis -> Bernstein control values at b0, b1, b2, b3 */
    double klm[4][3];
    for (int c = 0; c < 3; ++c) {
        const double *f = (c == 0) ? fk : ((c == 1) ? fl : fm);
        klm[0][c] = f[0];
        klm[1][c] = f[0] + f[1] / 3.0;
        klm[2][c] = f[0] + (2.0 * f[1] + f[2]) / 3.0;
        klm[3][c] = f[0] + f[1] + f[2] + f[3];
    }

    /* Solve exact 3x3 affine map from non-collinear control points (b0, b1, b3) */
    double M[3][3] = {
        {v[0][0], v[0][1], 1.0},
        {v[1][0], v[1][1], 1.0},
        {v[3][0], v[3][1], 1.0}
    };
    double det = M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
               - M[0][1]*(M[1][0]*M[2][2] - M[1][2]*M[2][0])
               + M[0][2]*(M[1][0]*M[2][1] - M[1][1]*M[2][0]);
    double inv[3][3] = {
        {(M[1][1]*M[2][2] - M[1][2]*M[2][1]) / det,
         (M[0][2]*M[2][1] - M[0][1]*M[2][2]) / det,
         (M[0][1]*M[1][2] - M[0][2]*M[1][1]) / det},
        {(M[1][2]*M[2][0] - M[1][0]*M[2][2]) / det,
         (M[0][0]*M[2][2] - M[0][2]*M[2][0]) / det,
         (M[0][2]*M[1][0] - M[0][0]*M[1][2]) / det},
        {(M[1][0]*M[2][1] - M[1][1]*M[2][0]) / det,
         (M[0][1]*M[2][0] - M[0][0]*M[2][1]) / det,
         (M[0][0]*M[1][1] - M[0][1]*M[1][0]) / det}
    };

    /* A[row=x,y,1][col=k,l,m] = inv * [klm0; klm1; klm3] */
    double A[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            A[r][c] = inv[r][0] * klm[0][c] + inv[r][1] * klm[1][c] + inv[r][2] * klm[3][c];
        }
    }
    /* GLSL mat3 is column-major: m * vec3(x,y,1) = col0*x + col1*y + col2*1 */
    col_major_mat3[0] = (float)A[0][0]; col_major_mat3[1] = (float)A[0][1]; col_major_mat3[2] = (float)A[0][2];
    col_major_mat3[3] = (float)A[1][0]; col_major_mat3[4] = (float)A[1][1]; col_major_mat3[5] = (float)A[1][2];
    col_major_mat3[6] = (float)A[2][0]; col_major_mat3[7] = (float)A[2][1]; col_major_mat3[8] = (float)A[2][2];

    /* Check interior sign at (ox + 0.25*R, oy + 0.25*R) */
    double tx = ox + 0.25 * radius;
    double ty = oy + 0.25 * radius;
    double tk = A[0][0] * tx + A[1][0] * ty + A[2][0];
    double tl = A[0][1] * tx + A[1][1] * ty + A[2][1];
    double tm = A[0][2] * tx + A[1][2] * ty + A[2][2];
    double tc = tk * tk * tk - tl * tm;
    *out_sign = (tc >= 0.0) ? 1.0f : -1.0f;
}

/* --- Shader 4 Output Struct (exact std430 byte layout, 104 bytes) --- */
typedef struct {
    uint32_t n;
    uint32_t scale;
    uint32_t a_lo;
    uint32_t a_hi;
    uint32_t a_half;
    uint32_t edge_band_count;
    uint32_t markov_strict_ok;
    uint32_t theorem6_holds;
    uint32_t subgroup_size;
    uint32_t pad0;
    uint64_t k_id_sum_q;
    uint64_t k_band_sum_q;
    uint64_t m2_q;
    uint64_t m2_per_term_q;
    uint64_t m2_exact_num;
    uint64_t m4_scaled_q;
    uint64_t abs_area_err_q14;
    uint64_t bound_rhs_q14;
} gpu_final_metacog_t;

static void dispatch_shader4_once(
    GLuint prog_reduce, GLuint prog_finalize,
    GLuint ssbo_uint, GLuint ssbo_float, GLuint ssbo_partial, GLuint ssbo_final,
    uint32_t n, uint32_t scale, uint32_t tau_lo, uint32_t tau_hi, uint32_t tau_half,
    uint32_t input_mode, uint32_t num_groups
) {
    gl.UseProgram(prog_reduce);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_uint);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo_float);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssbo_partial);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_n"), n);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_scale"), scale);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_tau_lo"), tau_lo);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_tau_hi"), tau_hi);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_tau_half"), tau_half);
    gl.Uniform1ui(gl.GetUniformLocation(prog_reduce, "u_input_mode"), input_mode);
    gl.DispatchCompute(num_groups, 1, 1);

    gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    gl.UseProgram(prog_finalize);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssbo_partial);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssbo_final);
    gl.Uniform1ui(gl.GetUniformLocation(prog_finalize, "u_num_partials"), num_groups);
    gl.Uniform1ui(gl.GetUniformLocation(prog_finalize, "u_n"), n);
    gl.Uniform1ui(gl.GetUniformLocation(prog_finalize, "u_scale"), scale);
    gl.Uniform1ui(gl.GetUniformLocation(prog_finalize, "u_tau_lo"), tau_lo);
    gl.DispatchCompute(1, 1, 1);

    gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
}

/* Measure compute batch with hardware GL_TIMESTAMP synchronized across Mesa iris's
 * separate IRIS_BATCH_RENDER and IRIS_BATCH_COMPUTE command rings via glFinish(). */
static void run_shader4_gpu(
    GLuint prog_reduce, GLuint prog_finalize,
    GLuint ssbo_uint, GLuint ssbo_float, GLuint ssbo_partial, GLuint ssbo_final,
    uint32_t n, uint32_t scale, uint32_t tau_lo, uint32_t tau_hi, uint32_t tau_half,
    uint32_t input_mode, uint32_t num_groups, int batch_k,
    gpu_final_metacog_t *out_stats, double *out_gpu_ms
) {
    if (out_gpu_ms && batch_k > 0) {
        GLuint qs[2] = {0, 0};
        gl.GenQueries(2, qs);
        gl.Finish();
        gl.QueryCounter(qs[0], GL_TIMESTAMP);
        gl.Finish();
        for (int k = 0; k < batch_k; ++k) {
            dispatch_shader4_once(
                prog_reduce, prog_finalize,
                ssbo_uint, ssbo_float, ssbo_partial, ssbo_final,
                n, scale, tau_lo, tau_hi, tau_half, input_mode, num_groups
            );
        }
        gl.Finish();
        gl.QueryCounter(qs[1], GL_TIMESTAMP);
        GLuint64 t0 = 0, t1 = 0;
        gl.GetQueryObjectui64v(qs[0], GL_QUERY_RESULT, &t0);
        gl.GetQueryObjectui64v(qs[1], GL_QUERY_RESULT, &t1);
        *out_gpu_ms = ((double)(t1 - t0) / 1e6) / (double)batch_k;
        gl.DeleteQueries(2, qs);
    } else {
        dispatch_shader4_once(
            prog_reduce, prog_finalize,
            ssbo_uint, ssbo_float, ssbo_partial, ssbo_final,
            n, scale, tau_lo, tau_hi, tau_half, input_mode, num_groups
        );
    }

    if (out_stats) {
        gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_final);
        gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)sizeof(*out_stats), out_stats);
    }
}

static void check_theorem6_parity(
    const char *label, const float *cov_buf, uint32_t n, uint16_t eps_q14,
    GLuint prog_reduce, GLuint prog_finalize,
    GLuint ssbo_uint, GLuint ssbo_float, GLuint ssbo_partial, GLuint ssbo_final,
    gpu_final_metacog_t *out_gpu, stencil_aliasing_audit_t *out_cpu, bool *out_exact_match
) {
    /* Upload GPU float coverage buffer */
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_float);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)((size_t)n * sizeof(float)), cov_buf, GL_STATIC_DRAW);

    uint32_t groups = (n + 255u) / 256u;
    if (groups > 256u) groups = 256u;
    if (groups == 0u) groups = 1u;

    run_shader4_gpu(
        prog_reduce, prog_finalize,
        ssbo_uint, ssbo_float, ssbo_partial, ssbo_final,
        n, 16384u, (uint32_t)eps_q14, (uint32_t)(16384u - eps_q14), 8192u,
        1u, groups, 0, out_gpu, NULL
    );

    /* Compute C99 CPU reference using identical floor(clamp(c,0,1)*16384 + 0.5) quantization */
    uint16_t *q14 = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    for (uint32_t i = 0; i < n; ++i) {
        float c = cov_buf[i];
        if (c < 0.0f) c = 0.0f;
        if (c > 1.0f) c = 1.0f;
        q14[i] = (uint16_t)floorf(c * 16384.0f + 0.5f);
    }
    if (!metacog_stencil_aliasing_audit_q14(q14, (size_t)n, eps_q14, out_cpu)) {
        fprintf(stderr, "FATAL: C99 Theorem 6 audit failed on %s\n", label);
        exit(8);
    }
    free(q14);

    bool ok = (out_gpu->a_half == out_cpu->a_half)
           && (out_gpu->a_lo == out_cpu->a_eps)
           && (out_gpu->a_hi == out_cpu->a_one_minus_eps)
           && (out_gpu->edge_band_count == out_cpu->edge_band_pixels)
           && (out_gpu->k_id_sum_q == out_cpu->k_id_q14)
           && (out_gpu->abs_area_err_q14 == out_cpu->abs_area_err_q14)
           && (out_gpu->bound_rhs_q14 == out_cpu->bound_rhs_q14)
           && ((out_gpu->theorem6_holds != 0u) == out_cpu->theorem6_holds);
    *out_exact_match = ok;
    if (!ok) {
        fprintf(stderr, "PARITY MISMATCH on %s!\n", label);
        exit(9);
    }
}

int main(int argc, char **argv) {
    const char *base_dir = (argc >= 2) ? argv[1] : ".";
    char out_dir[512];
    snprintf(out_dir, sizeof(out_dir), "%s/out", base_dir);
    mkdir(out_dir, 0755);

    /* 1. Open Intel Iris Xe Hardware Context via DRM/GBM + Headless EGL 1.5 */
    void *libgbm = dlopen("libgbm.so.1", RTLD_LAZY | RTLD_LOCAL);
    void *libegl = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
    void *libgl  = dlopen("libGL.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!libgbm || !libegl || !libgl) {
        fprintf(stderr, "FATAL: Failed to dlopen libgbm/libEGL/libGL: %s\n", dlerror());
        return 1;
    }

    pfn_gbm_create_device gbm_create_device;
    pfn_gbm_device_destroy gbm_device_destroy;
    pfn_eglGetProcAddress eglGetProcAddress;
    pfn_eglInitialize eglInitialize;
    pfn_eglBindAPI eglBindAPI;
    pfn_eglChooseConfig eglChooseConfig;
    pfn_eglCreateContext eglCreateContext;
    pfn_eglMakeCurrent eglMakeCurrent;
    pfn_eglDestroyContext eglDestroyContext;
    pfn_eglTerminate eglTerminate;

    {
        void *s;
        s = dlsym(libgbm, "gbm_create_device"); memcpy(&gbm_create_device, &s, sizeof(s));
        s = dlsym(libgbm, "gbm_device_destroy"); memcpy(&gbm_device_destroy, &s, sizeof(s));
        s = dlsym(libegl, "eglGetProcAddress"); memcpy(&eglGetProcAddress, &s, sizeof(s));
        s = dlsym(libegl, "eglInitialize"); memcpy(&eglInitialize, &s, sizeof(s));
        s = dlsym(libegl, "eglBindAPI"); memcpy(&eglBindAPI, &s, sizeof(s));
        s = dlsym(libegl, "eglChooseConfig"); memcpy(&eglChooseConfig, &s, sizeof(s));
        s = dlsym(libegl, "eglCreateContext"); memcpy(&eglCreateContext, &s, sizeof(s));
        s = dlsym(libegl, "eglMakeCurrent"); memcpy(&eglMakeCurrent, &s, sizeof(s));
        s = dlsym(libegl, "eglDestroyContext"); memcpy(&eglDestroyContext, &s, sizeof(s));
        s = dlsym(libegl, "eglTerminate"); memcpy(&eglTerminate, &s, sizeof(s));
    }

    int drm_fd = open("/dev/dri/renderD128", O_RDWR);
    if (drm_fd < 0) {
        fprintf(stderr, "FATAL: Cannot open /dev/dri/renderD128: %s\n", strerror(errno));
        return 1;
    }
    void *gbm_dev = gbm_create_device(drm_fd);
    if (!gbm_dev) {
        fprintf(stderr, "FATAL: gbm_create_device failed\n");
        return 1;
    }

    pfn_eglGetPlatformDisplayEXT eglGetPlatformDisplayEXT;
    {
        void *s = eglGetProcAddress("eglGetPlatformDisplayEXT");
        memcpy(&eglGetPlatformDisplayEXT, &s, sizeof(s));
    }
    EGLDisplay dpy = eglGetPlatformDisplayEXT(EGL_PLATFORM_GBM_KHR, gbm_dev, NULL);
    EGLint egl_maj = 0, egl_min = 0;
    if (!dpy || !eglInitialize(dpy, &egl_maj, &egl_min)) {
        fprintf(stderr, "FATAL: eglInitialize failed\n");
        return 1;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) {
        fprintf(stderr, "FATAL: eglBindAPI(EGL_OPENGL_API) failed\n");
        return 1;
    }

    const EGLint cfg_attribs[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    eglChooseConfig(dpy, cfg_attribs, &cfg, 1, &ncfg);

    const EGLint ctx_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 6,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE
    };
    EGLContext ctx = eglCreateContext(dpy, (ncfg > 0) ? cfg : NULL, EGL_NO_CONTEXT, ctx_attribs);
    if (!ctx || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        fprintf(stderr, "FATAL: Failed to create/bind OpenGL 4.6 Core context\n");
        return 1;
    }

    load_all_gl(eglGetProcAddress, libgl);

    const char *gl_vendor = (const char *)gl.GetString(GL_VENDOR);
    const char *gl_renderer = (const char *)gl.GetString(GL_RENDERER);
    const char *gl_version = (const char *)gl.GetString(GL_VERSION);
    const char *glsl_version = (const char *)gl.GetString(GL_SHADING_LANGUAGE_VERSION);

    /* HARD HARDWARE GUARD: Reject software rasterizers! */
    if (!gl_renderer || !strstr(gl_renderer, "Intel") ||
        strstr(gl_renderer, "llvmpipe") || strstr(gl_renderer, "softpipe") || strstr(gl_renderer, "swrast")) {
        fprintf(stderr, "FATAL: Non-Intel or software GL_RENDERER detected: %s\n", gl_renderer ? gl_renderer : "(null)");
        return 10;
    }

    GLint max_wg_inv = 0, max_shm = 0, sg_size = 0, n_ext = 0;
    gl.GetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &max_wg_inv);
    gl.GetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &max_shm);
    gl.GetIntegerv(GL_SUBGROUP_SIZE_KHR, &sg_size);
    gl.GetIntegerv(GL_NUM_EXTENSIONS, &n_ext);

    bool has_intel_cons_rast = false, has_pipe_stats = false, has_subgroup = false, has_timer = false;
    for (GLint i = 0; i < n_ext; ++i) {
        const char *ext = (const char *)gl.GetStringi(GL_EXTENSIONS, (GLuint)i);
        if (!ext) continue;
        if (strcmp(ext, "GL_INTEL_conservative_rasterization") == 0) has_intel_cons_rast = true;
        if (strcmp(ext, "GL_ARB_pipeline_statistics_query") == 0) has_pipe_stats = true;
        if (strcmp(ext, "GL_KHR_shader_subgroup") == 0) has_subgroup = true;
        if (strcmp(ext, "GL_ARB_timer_query") == 0) has_timer = true;
    }

    /* Core profile requires a bound VAO for glDrawArrays */
    GLuint empty_vao = 0;
    gl.GenVertexArrays(1, &empty_vao);
    gl.BindVertexArray(empty_vao);

    /* 2. Compile & Link All GLSL 4.60 Shaders */
    char p_vs_fs[512], p_vs_lbq[512], p_vs_lbc[512], p_vs_fan[512], p_vs_hull[512];
    char p_fs_s1[512], p_fs_lbq[512], p_fs_lbc[512], p_fs_slug[512], p_fs_solid[512], p_fs_earlyz[512];
    char p_cs_s3_naive[512], p_cs_s3_tag[512], p_cs_s3_edge[512];
    char p_cs_s4_red[512], p_cs_s4_fin[512];

    snprintf(p_vs_fs,     sizeof(p_vs_fs),     "%s/shaders/fullscreen_quad.vert", base_dir);
    snprintf(p_vs_lbq,    sizeof(p_vs_lbq),    "%s/shaders/loop_blinn_quad.vert", base_dir);
    snprintf(p_vs_lbc,    sizeof(p_vs_lbc),    "%s/shaders/loop_blinn_cubic.vert", base_dir);
    snprintf(p_vs_fan,    sizeof(p_vs_fan),    "%s/shaders/stencil_fan_2d.vert", base_dir);
    snprintf(p_vs_hull,   sizeof(p_vs_hull),   "%s/shaders/curve_hull_2d.vert", base_dir);
    snprintf(p_fs_s1,     sizeof(p_fs_s1),     "%s/shaders/shader1_fsmgdos_1bit.frag", base_dir);
    snprintf(p_fs_lbq,    sizeof(p_fs_lbq),    "%s/shaders/shader2_loop_blinn_quad.frag", base_dir);
    snprintf(p_fs_lbc,    sizeof(p_fs_lbc),    "%s/shaders/shader2_loop_blinn_cubic.frag", base_dir);
    snprintf(p_fs_slug,   sizeof(p_fs_slug),   "%s/shaders/shader2_slug_quad.frag", base_dir);
    snprintf(p_fs_solid,  sizeof(p_fs_solid),  "%s/shaders/shader3_solid_depth.frag", base_dir);
    snprintf(p_fs_earlyz, sizeof(p_fs_earlyz), "%s/shaders/shader3_slug_earlyz.frag", base_dir);
    snprintf(p_cs_s3_naive, sizeof(p_cs_s3_naive), "%s/shaders/shader3_bandpass_compute_naive.comp", base_dir);
    snprintf(p_cs_s3_tag,   sizeof(p_cs_s3_tag),   "%s/shaders/shader3_bandpass_compute_tag.comp", base_dir);
    snprintf(p_cs_s3_edge,  sizeof(p_cs_s3_edge),  "%s/shaders/shader3_bandpass_compute_edge.comp", base_dir);
    snprintf(p_cs_s4_red,   sizeof(p_cs_s4_red),   "%s/shaders/shader4_metacog_reduce.comp", base_dir);
    snprintf(p_cs_s4_fin,   sizeof(p_cs_s4_fin),   "%s/shaders/shader4_metacog_finalize.comp", base_dir);

    GLuint prog_s1       = link_vf_program(p_vs_fs,   p_fs_s1);
    GLuint prog_s2_lbq   = link_vf_program(p_vs_lbq,  p_fs_lbq);
    GLuint prog_s2_lbc   = link_vf_program(p_vs_lbc,  p_fs_lbc);
    GLuint prog_s2_slug  = link_vf_program(p_vs_fs,   p_fs_slug);
    GLuint prog_s3_fan   = link_vf_program(p_vs_fan,  p_fs_solid);
    GLuint prog_s3_fill  = link_vf_program(p_vs_fs,   p_fs_solid);
    GLuint prog_s3_hull  = link_vf_program(p_vs_hull, p_fs_solid);
    GLuint prog_s3_ez    = link_vf_program(p_vs_fs,   p_fs_earlyz);
    GLuint prog_s3_c_nv  = link_compute_program(p_cs_s3_naive);
    GLuint prog_s3_c_tag = link_compute_program(p_cs_s3_tag);
    GLuint prog_s3_c_edg = link_compute_program(p_cs_s3_edge);
    GLuint prog_s4_red   = link_compute_program(p_cs_s4_red);
    GLuint prog_s4_fin   = link_compute_program(p_cs_s4_fin);

    /* Create reusable FBOs */
    fbo_r32f_t fbo_32x20   = create_fbo_r32f(32, 20);
    fbo_r32f_t fbo_14x14   = create_fbo_r32f(14, 14);
    fbo_r32f_t fbo_32x32   = create_fbo_r32f(32, 32);
    fbo_r32f_t fbo_512     = create_fbo_r32f(512, 512);
    fbo_r32f_t fbo_1024_a  = create_fbo_r32f(1024, 1024);
    fbo_r32f_t fbo_1024_b  = create_fbo_r32f(1024, 1024);

    GLuint ssbo_curves = 0;
    gl.GenBuffers(1, &ssbo_curves);

    /* Allocate readback buffers */
    float *buf_32x20  = (float *)malloc(32u * 20u * sizeof(float));
    float *buf_14x14  = (float *)malloc(14u * 14u * sizeof(float));
    float *buf_32x32  = (float *)malloc(32u * 32u * sizeof(float));
    float *buf_512_s1 = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_512_lb = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_512_sl = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_512_qc = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_512_m1 = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_512_ms = (float *)malloc(512u * 512u * sizeof(float));
    float *buf_32x20_lb = (float *)malloc(32u * 20u * sizeof(float));
    float *buf_32x20_sl = (float *)malloc(32u * 20u * sizeof(float));
    float *buf_14x14_sl = (float *)malloc(14u * 14u * sizeof(float));
    float *buf_1024_nv  = (float *)malloc(1024u * 1024u * sizeof(float));
    float *buf_1024_bp  = (float *)malloc(1024u * 1024u * sizeof(float));
    float *buf_1024_cnv = (float *)malloc(1024u * 1024u * sizeof(float));
    float *buf_1024_cbp = (float *)malloc(1024u * 1024u * sizeof(float));

    char dump_path[640];
    gl.Disable(GL_DEPTH_TEST);
    gl.Disable(GL_STENCIL_TEST);

    enum { N_CURVES_S3 = 64, N_WARMUP = 5, N_RUNS = 30 };
    GLuint q_timers[N_RUNS];
    GLuint q_fstats = 0;
    gl.GenQueries(N_RUNS, q_timers);
    if (has_pipe_stats) gl.GenQueries(1, &q_fstats);

    /* =========================================================================
     * SHADER 1: FSMGDOS 1-Bit Stencil Reference (A_0.5)
     * ========================================================================= */
    gl.UseProgram(prog_s1);
    gl.Uniform1f(gl.GetUniformLocation(prog_s1, "u_depth_ndc"), 0.0f);

    /* 1a. Parabolic Arch 32x20 */
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_32x20.fbo);
    gl.Viewport(0, 0, 32, 20);
    gl.Uniform1i(gl.GetUniformLocation(prog_s1, "u_mode"), 0);
    gl.Uniform1f(gl.GetUniformLocation(prog_s1, "u_scale"), 1.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s1, "u_offset"), 0.0f, 0.0f);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 32, 20, GL_RED, GL_FLOAT, buf_32x20);
    snprintf(dump_path, sizeof(dump_path), "%s/s1_arch_32x20.f32", out_dir);
    save_float_dump(dump_path, buf_32x20, 32u * 20u);

    /* 1b. FSMGDOS 'm' 14x14 */
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_14x14.fbo);
    gl.Viewport(0, 0, 14, 14);
    gl.Uniform1i(gl.GetUniformLocation(prog_s1, "u_mode"), 1);
    gl.Uniform1f(gl.GetUniformLocation(prog_s1, "u_scale"), 1.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s1, "u_offset"), 0.0f, 0.0f);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 14, 14, GL_RED, GL_FLOAT, buf_14x14);
    snprintf(dump_path, sizeof(dump_path), "%s/s1_m_14x14.f32", out_dir);
    save_float_dump(dump_path, buf_14x14, 14u * 14u);

    /* 1c. Parabolic Arch 512x512 (scale=16, offset=(0, 96)) */
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_512.fbo);
    gl.Viewport(0, 0, 512, 512);
    gl.Uniform1i(gl.GetUniformLocation(prog_s1, "u_mode"), 0);
    gl.Uniform1f(gl.GetUniformLocation(prog_s1, "u_scale"), 16.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s1, "u_offset"), 0.0f, 96.0f);
    double s1_arch_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_s1);
    snprintf(dump_path, sizeof(dump_path), "%s/s1_arch_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_s1, 512u * 512u);

    /* 1d. FSMGDOS 'm' 512x512 (scale=32, offset=(32, 32)) */
    gl.Uniform1i(gl.GetUniformLocation(prog_s1, "u_mode"), 1);
    gl.Uniform1f(gl.GetUniformLocation(prog_s1, "u_scale"), 32.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s1, "u_offset"), 32.0f, 32.0f);
    double s1_m_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_m1);
    snprintf(dump_path, sizeof(dump_path), "%s/s1_m_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_m1, 512u * 512u);

    /* =========================================================================
     * SHADER 2: Loop-Blinn Quadratic, Loop-Blinn Cubic, and Slug Quadratic
     * ========================================================================= */
    /* 2a. Loop-Blinn Quadratic (q = u^2 - v + Hardware dFdx/dFdy AA) */
    gl.UseProgram(prog_s2_lbq);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_32x20.fbo);
    gl.Viewport(0, 0, 32, 20);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_resolution"), 32.0f, 20.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p0"), 2.0f, 2.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p1"), 16.0f, 30.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p2"), 30.0f, 2.0f);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 32, 20, GL_RED, GL_FLOAT, buf_32x20_lb);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_lb_quad_arch_32x20.f32", out_dir);
    save_float_dump(dump_path, buf_32x20_lb, 32u * 20u);

    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_512.fbo);
    gl.Viewport(0, 0, 512, 512);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_resolution"), 512.0f, 512.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p0"), 32.0f, 128.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p1"), 256.0f, 576.0f);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbq, "u_p2"), 480.0f, 128.0f);
    double s2_lbq_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_lb);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_lb_quad_arch_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_lb, 512u * 512u);

    /* 2b. Loop-Blinn Cubic (c = k^3 - l*m + Hardware dFdx/dFdy AA) on FSMGDOS Quarter Circle */
    float klm32[9], sign32 = 1.0f;
    compute_fsmgdos_qcircle_klm_mat3(4.0, 4.0, 24.0, klm32, &sign32);
    gl.UseProgram(prog_s2_lbc);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_32x32.fbo);
    gl.Viewport(0, 0, 32, 32);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbc, "u_resolution"), 32.0f, 32.0f);
    gl.UniformMatrix3fv(gl.GetUniformLocation(prog_s2_lbc, "u_klm_mat"), 1, GL_FALSE, klm32);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbc, "u_origin"), 4.0f, 4.0f);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_lbc, "u_radius"), 24.0f);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_lbc, "u_sign"), sign32);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 32, 32, GL_RED, GL_FLOAT, buf_32x32);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_lb_cubic_qcircle_32x32.f32", out_dir);
    save_float_dump(dump_path, buf_32x32, 32u * 32u);

    float klm512[9], sign512 = 1.0f;
    compute_fsmgdos_qcircle_klm_mat3(64.0, 64.0, 384.0, klm512, &sign512);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_512.fbo);
    gl.Viewport(0, 0, 512, 512);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbc, "u_resolution"), 512.0f, 512.0f);
    gl.UniformMatrix3fv(gl.GetUniformLocation(prog_s2_lbc, "u_klm_mat"), 1, GL_FALSE, klm512);
    gl.Uniform2f(gl.GetUniformLocation(prog_s2_lbc, "u_origin"), 64.0f, 64.0f);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_lbc, "u_radius"), 384.0f);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_lbc, "u_sign"), sign512);
    double s2_lbc_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_qc);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_lb_cubic_qcircle_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_qc, 512u * 512u);

    /* 2c. Slug Quadratic Ray-Intersection (a*t^2 - 2*b*t + c = 0) */
    gl.UseProgram(prog_s2_slug);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_slug, "u_depth_ndc"), 0.0f);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_curves);

    /* Slug Arch 32x20 (2 curves) */
    gpu_quad_curve_t arch_2[2];
    build_subdivided_arch_curves(2.0, 2.0, 16.0, 30.0, 30.0, 2.0, 1, 1, arch_2);
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_curves);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(arch_2), arch_2, GL_DYNAMIC_DRAW);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_32x20.fbo);
    gl.Viewport(0, 0, 32, 20);
    gl.Uniform1i(gl.GetUniformLocation(prog_s2_slug, "u_num_curves"), 2);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 32, 20, GL_RED, GL_FLOAT, buf_32x20_sl);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_slug_arch_32x20.f32", out_dir);
    save_float_dump(dump_path, buf_32x20_sl, 32u * 20u);

    /* Slug Arch 512x512 (2 curves) */
    gpu_quad_curve_t arch512_2[2];
    build_subdivided_arch_curves(32.0, 128.0, 256.0, 576.0, 480.0, 128.0, 1, 1, arch512_2);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(arch512_2), arch512_2, GL_DYNAMIC_DRAW);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_512.fbo);
    gl.Viewport(0, 0, 512, 512);
    gl.Uniform1i(gl.GetUniformLocation(prog_s2_slug, "u_num_curves"), 2);
    double s2_slug_arch_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_sl);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_slug_arch_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_sl, 512u * 512u);

    /* Slug 'm' glyph 14x14 & 512x512 (12 closed contour edges) */
    gpu_quad_curve_t m_12[12];
    build_m_glyph_contour(1.0, 0.0, 0.0, m_12);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(m_12), m_12, GL_DYNAMIC_DRAW);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_14x14.fbo);
    gl.Viewport(0, 0, 14, 14);
    gl.Uniform1i(gl.GetUniformLocation(prog_s2_slug, "u_num_curves"), 12);
    gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    gl.ReadPixels(0, 0, 14, 14, GL_RED, GL_FLOAT, buf_14x14_sl);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_slug_m_14x14.f32", out_dir);
    save_float_dump(dump_path, buf_14x14_sl, 14u * 14u);

    build_m_glyph_contour(32.0, 32.0, 32.0, m_12);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(m_12), m_12, GL_DYNAMIC_DRAW);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_512.fbo);
    gl.Viewport(0, 0, 512, 512);
    gl.Uniform1i(gl.GetUniformLocation(prog_s2_slug, "u_num_curves"), 12);
    double s2_slug_m_512_ms = time_draw_quad_ms(N_WARMUP, N_RUNS);
    gl.ReadPixels(0, 0, 512, 512, GL_RED, GL_FLOAT, buf_512_ms);
    snprintf(dump_path, sizeof(dump_path), "%s/s2_slug_m_512x512.f32", out_dir);
    save_float_dump(dump_path, buf_512_ms, 512u * 512u);

    /* =========================================================================
     * SHADER 3: Conservative-Rasterization Bandpass Edge Pre-Culling (1024x1024)
     * 64-curve subdivided Parabolic Arch (64,64),(512,960),(960,64)
     * ========================================================================= */
    gpu_quad_curve_t arch1024_64[N_CURVES_S3];
    build_subdivided_arch_curves(64.0, 64.0, 512.0, 960.0, 960.0, 64.0, 32, 32, arch1024_64);
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_curves);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(arch1024_64), arch1024_64, GL_STATIC_DRAW);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_curves);

    /* --- 3A. Graphics Pipeline: Naive Full-Grid Slug vs Bandpass Stencil+Early-Z --- */
    double gfx_naive_ms[N_RUNS], gfx_bp_ms[N_RUNS];
    GLuint64 gfx_naive_frag_inv = 0, gfx_bp_frag_inv = 0;

    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_1024_a.fbo);
    gl.Viewport(0, 0, 1024, 1024);
    gl.Disable(GL_DEPTH_TEST);
    gl.Disable(GL_STENCIL_TEST);
    gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    gl.UseProgram(prog_s2_slug);
    gl.Uniform1f(gl.GetUniformLocation(prog_s2_slug, "u_depth_ndc"), 0.0f);
    gl.Uniform1i(gl.GetUniformLocation(prog_s2_slug, "u_num_curves"), N_CURVES_S3);

    /* Non-stalling query ring (30 back-to-back GL_TIME_ELAPSED queries) prevents i915 RPS idle downclocking */
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        if (r == 0 && has_pipe_stats) gl.BeginQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB, q_fstats);
        if (r >= 0) gl.BeginQuery(GL_TIME_ELAPSED, q_timers[r]);
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        if (r >= 0) gl.EndQuery(GL_TIME_ELAPSED);
        if (r == 0 && has_pipe_stats) gl.EndQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB);
    }
    gl.Finish();
    for (int r = 0; r < N_RUNS; ++r) {
        GLuint64 ns = 0;
        gl.GetQueryObjectui64v(q_timers[r], GL_QUERY_RESULT, &ns);
        gfx_naive_ms[r] = (double)ns / 1e6;
    }
    if (has_pipe_stats) {
        gl.GetQueryObjectui64v(q_fstats, GL_QUERY_RESULT, &gfx_naive_frag_inv);
    }
    gl.ReadPixels(0, 0, 1024, 1024, GL_RED, GL_FLOAT, buf_1024_nv);

    /* Bandpass Graphics Pipeline (Pass 1A Stencil Fill + Pass 1B Conservative Hull + Pass 2 Early-Z Slug) */
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_1024_b.fbo);
    gl.Viewport(0, 0, 1024, 1024);

    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        if (r >= 0) gl.BeginQuery(GL_TIME_ELAPSED, q_timers[r]);

        /* Clear color=0.0, depth=0.0 (culled), stencil=0 */
        gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        gl.DepthMask(GL_TRUE);
        gl.StencilMask(0xFFu);
        gl.ClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        gl.ClearDepth(0.0);
        gl.ClearStencil(0);
        gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

        /* Pass 1A-i: Hardware Stencil triangle-fan winding (even-odd invert) */
        gl.Disable(GL_DEPTH_TEST);
        gl.DepthMask(GL_FALSE);
        gl.ColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        gl.Enable(GL_STENCIL_TEST);
        gl.StencilFunc(GL_ALWAYS, 0, 0xFFu);
        gl.StencilOp(GL_KEEP, GL_KEEP, GL_INVERT);
        gl.UseProgram(prog_s3_fan);
        gl.Uniform2f(gl.GetUniformLocation(prog_s3_fan, "u_resolution"), 1024.0f, 1024.0f);
        gl.Uniform2f(gl.GetUniformLocation(prog_s3_fan, "u_origin"), 0.0f, 0.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_fan, "u_color"), 0.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_fan, "u_frag_depth"), 0.0f);
        gl.DrawArrays(GL_TRIANGLES, 0, N_CURVES_S3 * 3);

        /* Pass 1A-ii: Solid interior fill (color=1.0, depth=0.0) where stencil != 0 */
        gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        gl.DepthMask(GL_TRUE);
        gl.Enable(GL_DEPTH_TEST);
        gl.DepthFunc(GL_ALWAYS);
        gl.StencilFunc(GL_NOTEQUAL, 0, 0xFFu);
        gl.StencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
        gl.UseProgram(prog_s3_fill);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_fill, "u_depth_ndc"), 0.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_fill, "u_color"), 1.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_fill, "u_frag_depth"), 0.0f);
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        /* Pass 1B: Conservative-Rasterization Bandpass Edge Hull (depth=0.5 on A_eps - A_{1-eps}) */
        gl.Disable(GL_STENCIL_TEST);
        gl.ColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        gl.DepthMask(GL_TRUE);
        gl.DepthFunc(GL_ALWAYS);
        if (has_intel_cons_rast) gl.Enable(GL_CONSERVATIVE_RASTERIZATION_INTEL);
        gl.UseProgram(prog_s3_hull);
        gl.Uniform2f(gl.GetUniformLocation(prog_s3_hull, "u_resolution"), 1024.0f, 1024.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_hull, "u_margin_px"), 1.75f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_hull, "u_color"), 0.0f);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_hull, "u_frag_depth"), 0.5f);
        gl.DrawArrays(GL_TRIANGLES, 0, N_CURVES_S3 * 6);
        if (has_intel_cons_rast) gl.Disable(GL_CONSERVATIVE_RASTERIZATION_INTEL);

        /* Pass 2: Hardware Early-Z Slug Analytic Shading ONLY on depth==0.5 edge band */
        gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        gl.DepthMask(GL_FALSE);
        gl.DepthFunc(GL_LESS); /* NDC z=-0.5 -> d=0.25; 0.25 < 0.5 passes, 0.25 < 0.0 CULLED! */
        gl.UseProgram(prog_s3_ez);
        gl.Uniform1f(gl.GetUniformLocation(prog_s3_ez, "u_depth_ndc"), -0.5f);
        gl.Uniform1i(gl.GetUniformLocation(prog_s3_ez, "u_num_curves"), N_CURVES_S3);
        if (r == 0 && has_pipe_stats) gl.BeginQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB, q_fstats);
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        if (r == 0 && has_pipe_stats) gl.EndQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB);

        if (r >= 0) gl.EndQuery(GL_TIME_ELAPSED);
    }
    gl.Finish();
    for (int r = 0; r < N_RUNS; ++r) {
        GLuint64 ns = 0;
        gl.GetQueryObjectui64v(q_timers[r], GL_QUERY_RESULT, &ns);
        gfx_bp_ms[r] = (double)ns / 1e6;
    }
    if (has_pipe_stats) {
        gl.GetQueryObjectui64v(q_fstats, GL_QUERY_RESULT, &gfx_bp_frag_inv);
    }
    gl.ReadPixels(0, 0, 1024, 1024, GL_RED, GL_FLOAT, buf_1024_bp);

    /* Exact pixel-by-pixel verification: Naive vs Bandpass Graphics */
    float gfx_max_diff = 0.0f;
    uint32_t gfx_mismatches = 0u;
    for (size_t i = 0; i < 1024u * 1024u; ++i) {
        float d = fabsf(buf_1024_nv[i] - buf_1024_bp[i]);
        if (d > gfx_max_diff) gfx_max_diff = d;
        if (d > 0.0f) gfx_mismatches++;
    }

    /* --- 3B. Compute Pipeline: Naive Full-Grid Slug vs Bandpass Indirect Compaction ---
     * Timed with hardware GL_TIMESTAMP synchronized across Mesa iris compute/render rings. */
    GLuint ssbo_c_out_nv = 0, ssbo_c_out_bp = 0, ssbo_indirect = 0, ssbo_edges = 0;
    GLuint q_ts[2] = {0, 0};
    gl.GenQueries(2, q_ts);
    gl.GenBuffers(1, &ssbo_c_out_nv);
    gl.GenBuffers(1, &ssbo_c_out_bp);
    gl.GenBuffers(1, &ssbo_indirect);
    gl.GenBuffers(1, &ssbo_edges);

    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_c_out_nv);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(1024u * 1024u * sizeof(float)), NULL, GL_DYNAMIC_COPY);
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_c_out_bp);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(1024u * 1024u * sizeof(float)), NULL, GL_DYNAMIC_COPY);
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_edges);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(1024u * 1024u * sizeof(uint32_t)), NULL, GL_DYNAMIC_COPY);
    uint32_t init_ind[4] = {0u, 1u, 1u, 0u};
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_indirect);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(init_ind), init_ind, GL_DYNAMIC_COPY);

    double cmp_naive_ms[N_RUNS], cmp_bp_ms[N_RUNS];
    enum { CMP_NV_BATCH = 2, CMP_BP_BATCH = 8 };
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_curves);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo_c_out_nv);
    gl.UseProgram(prog_s3_c_nv);
    gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_nv, "u_width"), 1024);
    gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_nv, "u_height"), 1024);
    gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_nv, "u_num_curves"), N_CURVES_S3);

    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        if (r >= 0) {
            gl.Finish();
            gl.QueryCounter(q_ts[0], GL_TIMESTAMP);
            gl.Finish();
        }
        int reps = (r >= 0) ? CMP_NV_BATCH : 1;
        for (int k = 0; k < reps; ++k) {
            gl.DispatchCompute(64, 64, 1);
            gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        if (r >= 0) {
            gl.Finish();
            gl.QueryCounter(q_ts[1], GL_TIMESTAMP);
            GLuint64 t0 = 0, t1 = 0;
            gl.GetQueryObjectui64v(q_ts[0], GL_QUERY_RESULT, &t0);
            gl.GetQueryObjectui64v(q_ts[1], GL_QUERY_RESULT, &t1);
            cmp_naive_ms[r] = ((double)(t1 - t0) / 1e6) / (double)CMP_NV_BATCH;
        }
    }
    gl.Finish();
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_c_out_nv);
    gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(1024u * 1024u * sizeof(float)), buf_1024_cnv);

    /* Bandpass Compute Pipeline (Tag + Warp-Ballot Compact -> glDispatchComputeIndirect) */
    uint32_t cmp_edge_count = 0u;
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        int reps = (r >= 0) ? CMP_BP_BATCH : 1;
        if (r >= 0) {
            gl.Finish();
            gl.QueryCounter(q_ts[0], GL_TIMESTAMP);
            gl.Finish();
        }
        for (int k = 0; k < reps; ++k) {
            gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_indirect);
            gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)sizeof(init_ind), init_ind);
            gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo_c_out_bp);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssbo_indirect);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssbo_edges);
            gl.UseProgram(prog_s3_c_tag);
            gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_tag, "u_width"), 1024);
            gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_tag, "u_height"), 1024);
            gl.Uniform2f(gl.GetUniformLocation(prog_s3_c_tag, "u_p0"), 64.0f, 64.0f);
            gl.Uniform2f(gl.GetUniformLocation(prog_s3_c_tag, "u_p1"), 512.0f, 960.0f);
            gl.Uniform2f(gl.GetUniformLocation(prog_s3_c_tag, "u_p2"), 960.0f, 64.0f);
            gl.Uniform1f(gl.GetUniformLocation(prog_s3_c_tag, "u_margin_px"), 2.0f);
            gl.DispatchCompute(64, 64, 1);

            gl.MemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo_curves);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo_c_out_bp);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssbo_indirect);
            gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssbo_edges);
            gl.BindBuffer(GL_DISPATCH_INDIRECT_BUFFER, ssbo_indirect);
            gl.UseProgram(prog_s3_c_edg);
            gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_edg, "u_width"), 1024);
            gl.Uniform1i(gl.GetUniformLocation(prog_s3_c_edg, "u_num_curves"), N_CURVES_S3);
            gl.DispatchComputeIndirect(0);
            gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        if (r >= 0) {
            gl.Finish();
            gl.QueryCounter(q_ts[1], GL_TIMESTAMP);
            GLuint64 t0 = 0, t1 = 0;
            gl.GetQueryObjectui64v(q_ts[0], GL_QUERY_RESULT, &t0);
            gl.GetQueryObjectui64v(q_ts[1], GL_QUERY_RESULT, &t1);
            cmp_bp_ms[r] = ((double)(t1 - t0) / 1e6) / (double)CMP_BP_BATCH;
        }
    }
    gl.DeleteQueries(2, q_ts);
    gl.Finish();
    uint32_t final_ind[4] = {0, 0, 0, 0};
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_indirect);
    gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)sizeof(final_ind), final_ind);
    cmp_edge_count = final_ind[3];
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_c_out_bp);
    gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(1024u * 1024u * sizeof(float)), buf_1024_cbp);

    float cmp_max_diff = 0.0f;
    uint32_t cmp_mismatches = 0u;
    float gfx_vs_cmp_max_diff = 0.0f;
    for (size_t i = 0; i < 1024u * 1024u; ++i) {
        float d = fabsf(buf_1024_cnv[i] - buf_1024_cbp[i]);
        if (d > cmp_max_diff) cmp_max_diff = d;
        if (d > 0.0f) cmp_mismatches++;
        float dg = fabsf(buf_1024_nv[i] - buf_1024_cbp[i]);
        if (dg > gfx_vs_cmp_max_diff) gfx_vs_cmp_max_diff = dg;
    }

    /* =========================================================================
     * SHADER 4: Parallel Operational Metacognition Compute Shader
     * (subgroupBallot + 32-bit bitCount + exact 64-bit GPU reduction)
     * ========================================================================= */
    GLuint ssbo_s4_u = 0, ssbo_s4_f = 0, ssbo_s4_p = 0, ssbo_s4_out = 0;
    gl.GenBuffers(1, &ssbo_s4_u);
    gl.GenBuffers(1, &ssbo_s4_f);
    gl.GenBuffers(1, &ssbo_s4_p);
    gl.GenBuffers(1, &ssbo_s4_out);

    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_p);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(256u * 64u), NULL, GL_DYNAMIC_COPY);
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_out);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(gpu_final_metacog_t), NULL, GL_DYNAMIC_COPY);

    /* 4a. Theorem 6 Aliasing Audit on GPU coverage fields vs C99 libfsmgdos_nvdi_metacog */
    const uint16_t eps_q14 = 164u; /* round(0.01 * 16384) == 164 */
    gpu_final_metacog_t g_th6_a32, g_th6_a512, g_th6_m14, g_th6_a1024;
    stencil_aliasing_audit_t c_th6_a32, c_th6_a512, c_th6_m14, c_th6_a1024;
    bool ok_a32 = false, ok_a512 = false, ok_m14 = false, ok_a1024 = false;

    check_theorem6_parity("arch_32x20_loop_blinn", buf_32x20_lb, 32u * 20u, eps_q14,
        prog_s4_red, prog_s4_fin, ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        &g_th6_a32, &c_th6_a32, &ok_a32);
    check_theorem6_parity("arch_512x512_loop_blinn", buf_512_lb, 512u * 512u, eps_q14,
        prog_s4_red, prog_s4_fin, ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        &g_th6_a512, &c_th6_a512, &ok_a512);
    check_theorem6_parity("m_14x14_slug", buf_14x14_sl, 14u * 14u, eps_q14,
        prog_s4_red, prog_s4_fin, ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        &g_th6_m14, &c_th6_m14, &ok_m14);
    check_theorem6_parity("arch_1024x1024_slug", buf_1024_nv, 1024u * 1024u, eps_q14,
        prog_s4_red, prog_s4_fin, ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        &g_th6_a1024, &c_th6_a1024, &ok_a1024);

    /* 4b. TinyZoe Q15 4-element exact 0-LSB parity */
    uint32_t tz_u32[4] = {22938u, 6554u, 2621u, 655u};
    uint16_t tz_u16[4] = {22938u, 6554u, 2621u, 655u};
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_u);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(tz_u32), tz_u32, GL_STATIC_DRAW);
    gpu_final_metacog_t g_tz;
    run_shader4_gpu(
        prog_s4_red, prog_s4_fin,
        ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        4u, 32768u, 1638u, 8192u, 16384u, 0u, 1u, 0, &g_tz, NULL
    );
    metacog_q_result_t c_tz;
    metacog_bandpass_eval_q(tz_u16, 4u, 32768u, 1638u, 8192u, &c_tz);
    bool tz_exact = (g_tz.a_lo == 3u) && (g_tz.a_hi == 1u)
                 && (g_tz.k_band_sum_q == 12453ull)
                 && (g_tz.m2_per_term_q == 17588ull)
                 && (g_tz.m2_q == 17590ull)
                 && (g_tz.a_lo == c_tz.a_lo)
                 && (g_tz.a_hi == c_tz.a_hi)
                 && (g_tz.edge_band_count == c_tz.edge_band_count)
                 && (g_tz.k_id_sum_q == c_tz.k_id_sum_q)
                 && (g_tz.k_band_sum_q == c_tz.k_band_sum_q)
                 && (g_tz.m2_q == c_tz.m2_q)
                 && (g_tz.m2_per_term_q == c_tz.m2_per_term_q)
                 && (g_tz.m2_exact_num == c_tz.m2_exact_num)
                 && (g_tz.m4_scaled_q == c_tz.m4_scaled_q)
                 && ((g_tz.markov_strict_ok != 0u) == c_tz.markov_strict_ok);
    if (!tz_exact) {
        fprintf(stderr, "FATAL: TinyZoe 0-LSB parity check FAILED!\n");
        return 11;
    }

    /* 4c. 65,536-element Q15 AND 1,048,576-element Q15 throughput & 0-LSB parity vs C99 CPU */
    enum { N_65K = 65536, N_1M = 1048576 };
    uint32_t *q65_u32 = (uint32_t *)malloc(N_65K * sizeof(uint32_t));
    uint16_t *q65_u16 = (uint16_t *)malloc(N_65K * sizeof(uint16_t));
    /* Deterministic LCG covering sub-floor, bandpass, and supra-cap Q15 values */
    uint32_t rng = 0x5A0E2026u;
    for (uint32_t i = 0; i < N_65K; ++i) {
        rng = rng * 1664525u + 1013904223u;
        uint32_t mode = rng & 7u;
        uint32_t val;
        if (mode < 4u)      val = (rng >> 16) % 1600u;           /* exterior/tail */
        else if (mode < 7u) val = 1639u + ((rng >> 16) % 6500u); /* mesoscopic band */
        else                val = 8200u + ((rng >> 16) % 24568u);/* high-mass core */
        q65_u32[i] = val;
        q65_u16[i] = (uint16_t)val;
    }

    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_u);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N_65K * sizeof(uint32_t)), q65_u32, GL_STATIC_DRAW);

    gpu_final_metacog_t g_65k;
    double gpu_65k_ms[N_RUNS];
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        double ms = 0.0;
        run_shader4_gpu(
            prog_s4_red, prog_s4_fin,
            ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
            N_65K, 32768u, 1638u, 8192u, 16384u, 0u, 256u, (r >= 0) ? 16 : 0,
            (r == N_RUNS - 1) ? &g_65k : NULL,
            (r >= 0) ? &ms : NULL
        );
        if (r >= 0) gpu_65k_ms[r] = ms;
    }

    metacog_q_result_t c_65k;
    double cpu_65k_ms[N_RUNS];
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        double t0 = now_ns_monotonic();
        metacog_bandpass_eval_q(q65_u16, N_65K, 32768u, 1638u, 8192u, &c_65k);
        double t1 = now_ns_monotonic();
        if (r >= 0) cpu_65k_ms[r] = (t1 - t0) / 1e6;
    }

    bool q65k_exact = (g_65k.a_lo == c_65k.a_lo)
                   && (g_65k.a_hi == c_65k.a_hi)
                   && (g_65k.edge_band_count == c_65k.edge_band_count)
                   && (g_65k.k_id_sum_q == c_65k.k_id_sum_q)
                   && (g_65k.k_band_sum_q == c_65k.k_band_sum_q)
                   && (g_65k.m2_q == c_65k.m2_q)
                   && (g_65k.m2_per_term_q == c_65k.m2_per_term_q)
                   && (g_65k.m2_exact_num == c_65k.m2_exact_num)
                   && (g_65k.m4_scaled_q == c_65k.m4_scaled_q)
                   && ((g_65k.markov_strict_ok != 0u) == c_65k.markov_strict_ok);
    if (!q65k_exact) {
        fprintf(stderr, "FATAL: 65536-element Q15 GPU-vs-C99 parity check FAILED!\n");
        return 12;
    }

    /* Also run 65,536-element Q14 parity check */
    uint32_t *q65_q14_u32 = (uint32_t *)malloc(N_65K * sizeof(uint32_t));
    uint16_t *q65_q14_u16 = (uint16_t *)malloc(N_65K * sizeof(uint16_t));
    for (uint32_t i = 0; i < N_65K; ++i) {
        q65_q14_u32[i] = q65_u32[i] >> 1u;
        q65_q14_u16[i] = (uint16_t)(q65_u32[i] >> 1u);
    }
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_u);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N_65K * sizeof(uint32_t)), q65_q14_u32, GL_STATIC_DRAW);
    gpu_final_metacog_t g_65k_q14;
    run_shader4_gpu(
        prog_s4_red, prog_s4_fin,
        ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
        N_65K, 16384u, 819u, 4096u, 8192u, 0u, 256u, 0, &g_65k_q14, NULL
    );
    metacog_q_result_t c_65k_q14;
    metacog_bandpass_eval_q(q65_q14_u16, N_65K, 16384u, 819u, 4096u, &c_65k_q14);
    bool q65k_q14_exact = (g_65k_q14.a_lo == c_65k_q14.a_lo)
                       && (g_65k_q14.a_hi == c_65k_q14.a_hi)
                       && (g_65k_q14.k_id_sum_q == c_65k_q14.k_id_sum_q)
                       && (g_65k_q14.k_band_sum_q == c_65k_q14.k_band_sum_q)
                       && (g_65k_q14.m2_q == c_65k_q14.m2_q)
                       && (g_65k_q14.m2_per_term_q == c_65k_q14.m2_per_term_q)
                       && (g_65k_q14.m2_exact_num == c_65k_q14.m2_exact_num)
                       && (g_65k_q14.m4_scaled_q == c_65k_q14.m4_scaled_q);
    if (!q65k_q14_exact) {
        fprintf(stderr, "FATAL: 65536-element Q14 GPU-vs-C99 parity check FAILED!\n");
        return 13;
    }

    /* 1,048,576-element (1M) Q15 scaling benchmark (shows GPU throughput past launch latency) */
    uint32_t *q1m_u32 = (uint32_t *)malloc(N_1M * sizeof(uint32_t));
    uint16_t *q1m_u16 = (uint16_t *)malloc(N_1M * sizeof(uint16_t));
    for (uint32_t i = 0; i < N_1M; ++i) {
        uint32_t v = q65_u32[i & (N_65K - 1u)];
        q1m_u32[i] = v;
        q1m_u16[i] = (uint16_t)v;
    }
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_s4_u);
    gl.BufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N_1M * sizeof(uint32_t)), q1m_u32, GL_STATIC_DRAW);
    gpu_final_metacog_t g_1m;
    double gpu_1m_ms[N_RUNS], cpu_1m_ms[N_RUNS];
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        double ms = 0.0;
        run_shader4_gpu(
            prog_s4_red, prog_s4_fin,
            ssbo_s4_u, ssbo_s4_f, ssbo_s4_p, ssbo_s4_out,
            N_1M, 32768u, 1638u, 8192u, 16384u, 0u, 256u, (r >= 0) ? 8 : 0,
            (r == N_RUNS - 1) ? &g_1m : NULL,
            (r >= 0) ? &ms : NULL
        );
        if (r >= 0) gpu_1m_ms[r] = ms;
    }
    metacog_q_result_t c_1m;
    for (int r = -N_WARMUP; r < N_RUNS; ++r) {
        double t0 = now_ns_monotonic();
        metacog_bandpass_eval_q(q1m_u16, N_1M, 32768u, 1638u, 8192u, &c_1m);
        double t1 = now_ns_monotonic();
        if (r >= 0) cpu_1m_ms[r] = (t1 - t0) / 1e6;
    }
    bool q1m_exact = (g_1m.a_lo == c_1m.a_lo)
                  && (g_1m.a_hi == c_1m.a_hi)
                  && (g_1m.k_id_sum_q == c_1m.k_id_sum_q)
                  && (g_1m.k_band_sum_q == c_1m.k_band_sum_q)
                  && (g_1m.m2_q == c_1m.m2_q)
                  && (g_1m.m2_per_term_q == c_1m.m2_per_term_q)
                  && (g_1m.m2_exact_num == c_1m.m2_exact_num)
                  && (g_1m.m4_scaled_q == c_1m.m4_scaled_q);
    if (!q1m_exact) {
        fprintf(stderr, "FATAL: 1M-element Q15 GPU-vs-C99 parity check FAILED!\n");
        return 14;
    }

    GLenum final_gl_err = gl.GetError();

    /* Compute timing summaries */
    double gfx_nv_med = median_ms(gfx_naive_ms, N_RUNS);
    double gfx_bp_med = median_ms(gfx_bp_ms, N_RUNS);
    double cmp_nv_med = median_ms(cmp_naive_ms, N_RUNS);
    double cmp_bp_med = median_ms(cmp_bp_ms, N_RUNS);
    double gpu_65k_med = median_ms(gpu_65k_ms, N_RUNS);
    double cpu_65k_med = median_ms(cpu_65k_ms, N_RUNS);
    double gpu_1m_med = median_ms(gpu_1m_ms, N_RUNS);
    double cpu_1m_med = median_ms(cpu_1m_ms, N_RUNS);

    /* Emit raw C99 GPU JSON summary */
    char json_path[640];
    snprintf(json_path, sizeof(json_path), "%s/iris_xe_raw.json", out_dir);
    FILE *jf = fopen(json_path, "w");
    if (!jf) {
        fprintf(stderr, "FATAL: Cannot write %s\n", json_path);
        return 15;
    }

    fprintf(jf, "{\n");
    fprintf(jf, "  \"device\": {\n");
    fprintf(jf, "    \"dri_device\": \"/dev/dri/renderD128\",\n");
    fprintf(jf, "    \"egl_version\": \"%d.%d\",\n", (int)egl_maj, (int)egl_min);
    fprintf(jf, "    \"gl_vendor\": \"%s\",\n", gl_vendor);
    fprintf(jf, "    \"gl_renderer\": \"%s\",\n", gl_renderer);
    fprintf(jf, "    \"gl_version\": \"%s\",\n", gl_version);
    fprintf(jf, "    \"glsl_version\": \"%s\",\n", glsl_version);
    fprintf(jf, "    \"hardware_accelerated\": true,\n");
    fprintf(jf, "    \"gl_subgroup_size_khr\": %d,\n", (int)sg_size);
    fprintf(jf, "    \"max_compute_work_group_invocations\": %d,\n", (int)max_wg_inv);
    fprintf(jf, "    \"max_compute_shared_memory_bytes\": %d,\n", (int)max_shm);
    fprintf(jf, "    \"ext_intel_conservative_rasterization\": %s,\n", has_intel_cons_rast ? "true" : "false");
    fprintf(jf, "    \"ext_arb_pipeline_statistics_query\": %s,\n", has_pipe_stats ? "true" : "false");
    fprintf(jf, "    \"ext_khr_shader_subgroup\": %s,\n", has_subgroup ? "true" : "false");
    fprintf(jf, "    \"ext_arb_timer_query\": %s,\n", has_timer ? "true" : "false");
    fprintf(jf, "    \"final_gl_error\": %u,\n", (unsigned)final_gl_err);
    fprintf(jf, "    \"timing_methodology\": \"GL_TIME_ELAPSED on IRIS_BATCH_RENDER for graphics passes; glFinish-synchronized batched GL_TIMESTAMP across IRIS_BATCH_COMPUTE for compute passes (N=30 median after 5 warmup runs)\"\n");
    fprintf(jf, "  },\n");

    fprintf(jf, "  \"shader1_2_gpu_512x512_timings_ms\": {\n");
    fprintf(jf, "    \"shader1_fsmgdos_1bit_arch_512x512\": %.6f,\n", s1_arch_512_ms);
    fprintf(jf, "    \"shader1_fsmgdos_1bit_m_512x512\": %.6f,\n", s1_m_512_ms);
    fprintf(jf, "    \"shader2a_loop_blinn_quad_arch_512x512\": %.6f,\n", s2_lbq_512_ms);
    fprintf(jf, "    \"shader2b_loop_blinn_cubic_qcircle_512x512\": %.6f,\n", s2_lbc_512_ms);
    fprintf(jf, "    \"shader2c_slug_quad_arch_512x512\": %.6f,\n", s2_slug_arch_512_ms);
    fprintf(jf, "    \"shader2c_slug_quad_m_512x512\": %.6f\n", s2_slug_m_512_ms);
    fprintf(jf, "  },\n");

    fprintf(jf, "  \"shader3_bandpass_1024x1024\": {\n");
    fprintf(jf, "    \"width\": 1024, \"height\": 1024, \"total_pixels\": 1048576, \"num_curves\": %d,\n", N_CURVES_S3);
    fprintf(jf, "    \"warmup_runs\": %d, \"timed_runs\": %d,\n", N_WARMUP, N_RUNS);
    fprintf(jf, "    \"graphics_earlyz_stencil\": {\n");
    fprintf(jf, "      \"naive_median_ms\": %.6f,\n", gfx_nv_med);
    fprintf(jf, "      \"naive_mean_ms\": %.6f,\n", mean_ms(gfx_naive_ms, N_RUNS));
    fprintf(jf, "      \"naive_min_ms\": %.6f,\n", min_ms(gfx_naive_ms, N_RUNS));
    fprintf(jf, "      \"bandpass_median_ms\": %.6f,\n", gfx_bp_med);
    fprintf(jf, "      \"bandpass_mean_ms\": %.6f,\n", mean_ms(gfx_bp_ms, N_RUNS));
    fprintf(jf, "      \"bandpass_min_ms\": %.6f,\n", min_ms(gfx_bp_ms, N_RUNS));
    fprintf(jf, "      \"speedup_ratio\": %.4f,\n", gfx_nv_med / gfx_bp_med);
    fprintf(jf, "      \"naive_fragment_shader_invocations\": %llu,\n", (unsigned long long)gfx_naive_frag_inv);
    fprintf(jf, "      \"bandpass_slug_fragment_shader_invocations\": %llu,\n", (unsigned long long)gfx_bp_frag_inv);
    fprintf(jf, "      \"fragment_invocation_cull_pct\": %.4f,\n",
            gfx_naive_frag_inv ? (100.0 * (1.0 - (double)gfx_bp_frag_inv / (double)gfx_naive_frag_inv)) : 0.0);
    fprintf(jf, "      \"max_abs_pixel_diff\": %.9f,\n", (double)gfx_max_diff);
    fprintf(jf, "      \"mismatch_pixels\": %u\n", (unsigned)gfx_mismatches);
    fprintf(jf, "    },\n");
    fprintf(jf, "    \"compute_indirect_compaction\": {\n");
    fprintf(jf, "      \"naive_median_ms\": %.6f,\n", cmp_nv_med);
    fprintf(jf, "      \"naive_mean_ms\": %.6f,\n", mean_ms(cmp_naive_ms, N_RUNS));
    fprintf(jf, "      \"naive_min_ms\": %.6f,\n", min_ms(cmp_naive_ms, N_RUNS));
    fprintf(jf, "      \"bandpass_median_ms\": %.6f,\n", cmp_bp_med);
    fprintf(jf, "      \"bandpass_mean_ms\": %.6f,\n", mean_ms(cmp_bp_ms, N_RUNS));
    fprintf(jf, "      \"bandpass_min_ms\": %.6f,\n", min_ms(cmp_bp_ms, N_RUNS));
    fprintf(jf, "      \"speedup_ratio\": %.4f,\n", cmp_nv_med / cmp_bp_med);
    fprintf(jf, "      \"compacted_edge_pixels\": %u,\n", (unsigned)cmp_edge_count);
    fprintf(jf, "      \"pixel_cull_pct\": %.4f,\n", 100.0 * (1.0 - (double)cmp_edge_count / 1048576.0));
    fprintf(jf, "      \"max_abs_pixel_diff\": %.9f,\n", (double)cmp_max_diff);
    fprintf(jf, "      \"mismatch_pixels\": %u,\n", (unsigned)cmp_mismatches);
    fprintf(jf, "      \"gfx_vs_compute_max_abs_diff\": %.9f\n", (double)gfx_vs_cmp_max_diff);
    fprintf(jf, "    }\n");
    fprintf(jf, "  },\n");

    fprintf(jf, "  \"shader4_metacog_compute\": {\n");
    fprintf(jf, "    \"subgroup_size_executed\": %u,\n", (unsigned)g_65k.subgroup_size);
    fprintf(jf, "    \"theorem6_gpu_vs_c99_audits\": {\n");
    const char *th6_names[4] = {"arch_32x20_loop_blinn", "arch_512x512_loop_blinn", "m_14x14_slug", "arch_1024x1024_slug"};
    gpu_final_metacog_t th6_g[4] = {g_th6_a32, g_th6_a512, g_th6_m14, g_th6_a1024};
    stencil_aliasing_audit_t th6_c[4] = {c_th6_a32, c_th6_a512, c_th6_m14, c_th6_a1024};
    bool th6_ok[4] = {ok_a32, ok_a512, ok_m14, ok_a1024};
    for (int i = 0; i < 4; ++i) {
        fprintf(jf, "      \"%s\": {\n", th6_names[i]);
        fprintf(jf, "        \"n_pixels\": %u,\n", (unsigned)th6_c[i].n_pixels);
        fprintf(jf, "        \"a_half\": %u, \"a_eps\": %u, \"a_one_minus_eps\": %u,\n",
                (unsigned)th6_g[i].a_half, (unsigned)th6_g[i].a_lo, (unsigned)th6_g[i].a_hi);
        fprintf(jf, "        \"edge_band_pixels\": %u,\n", (unsigned)th6_g[i].edge_band_count);
        fprintf(jf, "        \"bandpass_cull_ratio\": %.6f,\n",
                1.0 - (double)th6_g[i].edge_band_count / (double)th6_c[i].n_pixels);
        fprintf(jf, "        \"k_id_q14\": %llu,\n", (unsigned long long)th6_g[i].k_id_sum_q);
        fprintf(jf, "        \"analytic_ink_area_px\": %.6f,\n", (double)th6_g[i].k_id_sum_q / 16384.0);
        fprintf(jf, "        \"abs_area_err_q14\": %llu,\n", (unsigned long long)th6_g[i].abs_area_err_q14);
        fprintf(jf, "        \"bound_rhs_q14\": %llu,\n", (unsigned long long)th6_g[i].bound_rhs_q14);
        fprintf(jf, "        \"theorem6_holds\": %s,\n", th6_g[i].theorem6_holds ? "true" : "false");
        fprintf(jf, "        \"exact_c99_0lsb_match\": %s\n", th6_ok[i] ? "true" : "false");
        fprintf(jf, "      }%s\n", (i < 3) ? "," : "");
    }
    fprintf(jf, "    },\n");

    fprintf(jf, "    \"tinyzoe_q15_vector\": {\n");
    fprintf(jf, "      \"input_q15\": [22938, 6554, 2621, 655],\n");
    fprintf(jf, "      \"a_lo\": %u, \"a_hi\": %u, \"edge_band_count\": %u,\n",
            (unsigned)g_tz.a_lo, (unsigned)g_tz.a_hi, (unsigned)g_tz.edge_band_count);
    fprintf(jf, "      \"k_id_sum_q\": %llu, \"k_band_sum_q\": %llu,\n",
            (unsigned long long)g_tz.k_id_sum_q, (unsigned long long)g_tz.k_band_sum_q);
    fprintf(jf, "      \"m2_q\": %llu, \"m2_per_term_q\": %llu, \"m2_exact_num\": %llu, \"m4_scaled_q\": %llu,\n",
            (unsigned long long)g_tz.m2_q, (unsigned long long)g_tz.m2_per_term_q,
            (unsigned long long)g_tz.m2_exact_num, (unsigned long long)g_tz.m4_scaled_q);
    fprintf(jf, "      \"markov_strict_ok\": %s,\n", g_tz.markov_strict_ok ? "true" : "false");
    fprintf(jf, "      \"exact_c99_0lsb_match\": %s\n", tz_exact ? "true" : "false");
    fprintf(jf, "    },\n");

    fprintf(jf, "    \"buffer_65536_q15\": {\n");
    fprintf(jf, "      \"n_elements\": %d, \"scale\": 32768, \"tau_lo\": 1638, \"tau_hi\": 8192,\n", N_65K);
    fprintf(jf, "      \"gpu_median_ms\": %.6f, \"gpu_min_ms\": %.6f,\n", gpu_65k_med, min_ms(gpu_65k_ms, N_RUNS));
    fprintf(jf, "      \"cpu_c99_median_ms\": %.6f, \"cpu_c99_min_ms\": %.6f,\n", cpu_65k_med, min_ms(cpu_65k_ms, N_RUNS));
    fprintf(jf, "      \"gpu_throughput_melems_per_s\": %.3f,\n", ((double)N_65K / (gpu_65k_med * 1e-3)) / 1e6);
    fprintf(jf, "      \"cpu_throughput_melems_per_s\": %.3f,\n", ((double)N_65K / (cpu_65k_med * 1e-3)) / 1e6);
    fprintf(jf, "      \"gpu_vs_cpu_speedup\": %.4f,\n", cpu_65k_med / gpu_65k_med);
    fprintf(jf, "      \"a_lo\": %u, \"a_hi\": %u, \"edge_band_count\": %u,\n",
            (unsigned)g_65k.a_lo, (unsigned)g_65k.a_hi, (unsigned)g_65k.edge_band_count);
    fprintf(jf, "      \"k_id_sum_q\": %llu, \"k_band_sum_q\": %llu,\n",
            (unsigned long long)g_65k.k_id_sum_q, (unsigned long long)g_65k.k_band_sum_q);
    fprintf(jf, "      \"m2_q\": %llu, \"m2_per_term_q\": %llu, \"m2_exact_num\": %llu, \"m4_scaled_q\": %llu,\n",
            (unsigned long long)g_65k.m2_q, (unsigned long long)g_65k.m2_per_term_q,
            (unsigned long long)g_65k.m2_exact_num, (unsigned long long)g_65k.m4_scaled_q);
    fprintf(jf, "      \"exact_c99_0lsb_match\": %s\n", q65k_exact ? "true" : "false");
    fprintf(jf, "    },\n");

    fprintf(jf, "    \"buffer_65536_q14\": {\n");
    fprintf(jf, "      \"n_elements\": %d, \"scale\": 16384, \"tau_lo\": 819, \"tau_hi\": 4096,\n", N_65K);
    fprintf(jf, "      \"a_lo\": %u, \"a_hi\": %u, \"k_band_sum_q\": %llu, \"m2_per_term_q\": %llu,\n",
            (unsigned)g_65k_q14.a_lo, (unsigned)g_65k_q14.a_hi,
            (unsigned long long)g_65k_q14.k_band_sum_q, (unsigned long long)g_65k_q14.m2_per_term_q);
    fprintf(jf, "      \"exact_c99_0lsb_match\": %s\n", q65k_q14_exact ? "true" : "false");
    fprintf(jf, "    },\n");

    fprintf(jf, "    \"buffer_1048576_q15_scaling\": {\n");
    fprintf(jf, "      \"n_elements\": %d, \"scale\": 32768,\n", N_1M);
    fprintf(jf, "      \"gpu_median_ms\": %.6f, \"cpu_c99_median_ms\": %.6f,\n", gpu_1m_med, cpu_1m_med);
    fprintf(jf, "      \"gpu_throughput_melems_per_s\": %.3f,\n", ((double)N_1M / (gpu_1m_med * 1e-3)) / 1e6);
    fprintf(jf, "      \"cpu_throughput_melems_per_s\": %.3f,\n", ((double)N_1M / (cpu_1m_med * 1e-3)) / 1e6);
    fprintf(jf, "      \"gpu_vs_cpu_speedup\": %.4f,\n", cpu_1m_med / gpu_1m_med);
    fprintf(jf, "      \"exact_c99_0lsb_match\": %s\n", q1m_exact ? "true" : "false");
    fprintf(jf, "    }\n");
    fprintf(jf, "  }\n");
    fprintf(jf, "}\n");
    fclose(jf);

    printf("IRIS_XE_BENCHMARK_OK renderer=\"%s\" version=\"%s\"\n", gl_renderer, gl_version);
    printf("  Shader 3 Gfx Early-Z (1024x1024, 64 curves): naive=%.4f ms vs bandpass=%.4f ms (%.2fx speedup, diff=%.9f, frag_cull=%.2f%%)\n",
           gfx_nv_med, gfx_bp_med, gfx_nv_med / gfx_bp_med, (double)gfx_max_diff,
           gfx_naive_frag_inv ? (100.0 * (1.0 - (double)gfx_bp_frag_inv / (double)gfx_naive_frag_inv)) : 0.0);
    printf("  Shader 3 Compute Indirect (1024x1024, 64 curves): naive=%.4f ms vs bandpass=%.4f ms (%.2fx speedup, diff=%.9f, edge_px=%u)\n",
           cmp_nv_med, cmp_bp_med, cmp_nv_med / cmp_bp_med, (double)cmp_max_diff, (unsigned)cmp_edge_count);
    printf("  Shader 4 Compute 65536 Q15: gpu=%.4f ms (%.1f Melem/s) vs cpu=%.4f ms (%.1f Melem/s), 0-LSB=OK\n",
           gpu_65k_med, ((double)N_65K / (gpu_65k_med * 1e-3)) / 1e6,
           cpu_65k_med, ((double)N_65K / (cpu_65k_med * 1e-3)) / 1e6);
    printf("  Shader 4 Compute 1M Q15:    gpu=%.4f ms (%.1f Melem/s) vs cpu=%.4f ms (%.1f Melem/s) [%.2fx], 0-LSB=OK\n",
           gpu_1m_med, ((double)N_1M / (gpu_1m_med * 1e-3)) / 1e6,
           cpu_1m_med, ((double)N_1M / (cpu_1m_med * 1e-3)) / 1e6, cpu_1m_med / gpu_1m_med);

    /* Cleanup */
    free(buf_32x20); free(buf_14x14); free(buf_32x32);
    free(buf_512_s1); free(buf_512_lb); free(buf_512_sl); free(buf_512_qc);
    free(buf_512_m1); free(buf_512_ms);
    free(buf_32x20_lb); free(buf_32x20_sl); free(buf_14x14_sl);
    free(buf_1024_nv); free(buf_1024_bp); free(buf_1024_cnv); free(buf_1024_cbp);
    free(q65_u32); free(q65_u16); free(q65_q14_u32); free(q65_q14_u16);
    free(q1m_u32); free(q1m_u16);

    gl.DeleteQueries(N_RUNS, q_timers);
    if (has_pipe_stats) gl.DeleteQueries(1, &q_fstats);
    gl.DeleteBuffers(1, &ssbo_curves);
    gl.DeleteBuffers(1, &ssbo_c_out_nv);
    gl.DeleteBuffers(1, &ssbo_c_out_bp);
    gl.DeleteBuffers(1, &ssbo_indirect);
    gl.DeleteBuffers(1, &ssbo_edges);
    gl.DeleteBuffers(1, &ssbo_s4_u);
    gl.DeleteBuffers(1, &ssbo_s4_f);
    gl.DeleteBuffers(1, &ssbo_s4_p);
    gl.DeleteBuffers(1, &ssbo_s4_out);

    destroy_fbo_r32f(&fbo_32x20);
    destroy_fbo_r32f(&fbo_14x14);
    destroy_fbo_r32f(&fbo_32x32);
    destroy_fbo_r32f(&fbo_512);
    destroy_fbo_r32f(&fbo_1024_a);
    destroy_fbo_r32f(&fbo_1024_b);

    gl.DeleteProgram(prog_s1); gl.DeleteProgram(prog_s2_lbq); gl.DeleteProgram(prog_s2_lbc);
    gl.DeleteProgram(prog_s2_slug); gl.DeleteProgram(prog_s3_fan); gl.DeleteProgram(prog_s3_fill);
    gl.DeleteProgram(prog_s3_hull); gl.DeleteProgram(prog_s3_ez); gl.DeleteProgram(prog_s3_c_nv);
    gl.DeleteProgram(prog_s3_c_tag); gl.DeleteProgram(prog_s3_c_edg);
    gl.DeleteProgram(prog_s4_red); gl.DeleteProgram(prog_s4_fin);
    gl.DeleteVertexArrays(1, &empty_vao);

    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    gbm_device_destroy(gbm_dev);
    close(drm_fd);
    dlclose(libgl); dlclose(libegl); dlclose(libgbm);

    return (final_gl_err == GL_NO_ERROR && gfx_mismatches == 0u && cmp_mismatches == 0u) ? 0 : 16;
}
