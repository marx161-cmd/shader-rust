// Thin C shim over REBOUND 5.2.2 for Rust (shader-rust rebound-sys). Only what ctrl_ringbox sim.py uses through the
// Python package: create (ias15, collision "line", save_messages = 1 like rebound.Simulation), add, remove, integrate,
// particle array access, collision resolve callback, energy / angular momentum, binary (pickle) round trip.
#include <stdlib.h>
#include <string.h>
#include "rebound.h"
#include "simulationarchive.h"
#include "binarydata.h"
#include "rebound_internal.h"

struct reb_simulation* rbx_create(void){
    struct reb_simulation* r = reb_simulation_create();
    r->save_messages = 1;
    return r;
}
void rbx_free(struct reb_simulation* r){ reb_simulation_free(r); }
void rbx_setup_ringbox(struct reb_simulation* r){
    r->G = 1.0;
    reb_simulation_set_integrator(r, "ias15");
    r->collision = REB_COLLISION_LINE;
}
void rbx_set_resolve(struct reb_simulation* r, enum REB_COLLISION_RESOLVE_OUTCOME (*f)(struct reb_simulation* const, struct reb_collision)){
    r->collision_resolve = f;
}
double rbx_t(struct reb_simulation* r){ return r->t; }
void rbx_set_t(struct reb_simulation* r, double t){ r->t = t; }
double rbx_dt(struct reb_simulation* r){ return r->dt; }
double rbx_G(struct reb_simulation* r){ return r->G; }
size_t rbx_n(struct reb_simulation* r){ return r->N; }
struct reb_particle* rbx_particles(struct reb_simulation* r){ return r->particles; }
size_t rbx_particle_size(void){ return sizeof(struct reb_particle); }
void rbx_add(struct reb_simulation* r, double m, double rad, double x, double y, double z, double vx, double vy, double vz){
    struct reb_particle p = {0};
    p.m = m; p.r = rad; p.x = x; p.y = y; p.z = z; p.vx = vx; p.vy = vy; p.vz = vz;
    reb_simulation_add(r, p);
}
int rbx_remove(struct reb_simulation* r, size_t i){ return reb_simulation_remove_particle(r, i); }
// Python: integrate(tmax, exact_finish_time=1)
int rbx_integrate(struct reb_simulation* r, double tmax){
    r->exact_finish_time = 1;
    return (int)reb_simulation_integrate(r, tmax);
}
void rbx_move_to_com(struct reb_simulation* r){ reb_simulation_move_to_com(r); }
double rbx_energy(struct reb_simulation* r){ return reb_simulation_energy(r); }
void rbx_angular_momentum(struct reb_simulation* r, double* out){
    struct reb_vec3d L = reb_simulation_angular_momentum(r);
    out[0] = L.x; out[1] = L.y; out[2] = L.z;
}
// pop one message (0 = none); type char in buf[0] as in the Python wrapper ('i', 'w', 'e')
int rbx_pop_message(struct reb_simulation* r, char* buf){ return r->messages ? reb_pop_message(r->messages, buf) : 0; }
// Simulation.__reduce__: reb_binarydata_simulation_to_stream; caller frees with rbx_free_buf
void rbx_to_bytes(struct reb_simulation* r, char** buf, size_t* size){ reb_binarydata_simulation_to_stream(r, buf, size); }
void rbx_free_buf(char* buf){ free(buf); }
// Simulation(bytes): Simulationarchive from buffer, then init a fresh simulation from its last snapshot
struct reb_simulation* rbx_from_bytes(char* buf, size_t size, int* warnings){
    enum REB_BINARYDATA_ERROR_CODE w = 0;
    struct reb_simulationarchive* sa = reb_simulationarchive_create_from_buffer_with_messages(buf, size, &w);
    if (!sa) { *warnings = (int)w; return NULL; }
    struct reb_simulation* r = reb_simulation_create();
    r->save_messages = 1;
    enum REB_BINARYDATA_ERROR_CODE w2 = 0;
    reb_simulation_init_from_simulationarchive_with_messages(r, sa, -1, &w2);
    reb_simulationarchive_free(sa);
    *warnings = (int)(w | w2);
    return r;
}
