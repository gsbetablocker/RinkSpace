/* Reduced bounded quadratic merit for scalar local coordinates.
 * Every line evaluation minimizes the SAME damped quadratic over the original
 * station intervals. The shared line is safeguarded before changing its active
 * set, preventing the full-step face cycle and uphill conditional completion.
 */
struct QuadraticLine {double a,b,c,e,diagonal;};
__global__ void lm_qp_capture_line(LinearView l,SolverView s,double* anchor,double* direction){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<l.q){anchor[j]=s.applied[j];direction[j]=s.step[j]-s.applied[j];}
}
__global__ void lm_qp_apply_saved_line(LinearView l,SolverView s,const double* anchor,const double* direction,double alpha,double* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;double change=0.;if(j<l.q){double x=alpha==0.?anchor[j]:anchor[j]+alpha*direction[j];
        change=fabs(x-anchor[j]);s.step[j]=s.applied[j]=x;}
    change=block_reduce<1>(change);if(!threadIdx.x)atomic_max_nonnegative(out+3,change);
}
__device__ inline QuadraticLine lm_qp_line_at(LinearView l,SolverView s,const double* h,const double* g,int ci){
    const auto c=l.components[ci];const int q=c.q_count;QuadraticLine line{};
    if(c.local_count){int id=s.locals[c.local_begin];line.c=g[c.g+q];
        for(int j=0;j<q;++j){int k=l.columns[c.q_begin+j];double b=component_h(h,c,q,j);
            line.c+=b*s.applied[k];line.e+=b*(s.step[k]-s.applied[k]);}
        line.diagonal=component_h(h,c,q,q)+s.scalars[0]*s.damping[l.q+id];}
    if(c.normal_rank==2){double x[2]{},d[2]{};
        for(int j=0;j<q;++j){int k=l.columns[c.q_begin+j];double direction=s.step[k]-s.applied[k];line.a+=g[c.g+j]*direction;
            for(int row=0;row<2;++row){double a=h[c.packed_h+size_t(row)*(c.normal_stride?c.normal_stride:c.dim)+j];x[row]+=a*s.applied[k];d[row]+=a*direction;}}
        for(int row=0;row<2;++row){line.a+=x[row]*d[row];line.b+=d[row]*d[row];}
    }else for(int i=0;i<q;++i){int ki=l.columns[c.q_begin+i];double d=s.step[ki]-s.applied[ki],gradient=g[c.g+i],along=0.;
        for(int j=0;j<q;++j){int kj=l.columns[c.q_begin+j];double a=component_h(h,c,i,j);gradient+=a*s.applied[kj];along+=a*(s.step[kj]-s.applied[kj]);}
        line.a+=gradient*d;line.b+=d*along;}
    return line;
}
__global__ void lm_qp_prepare_line(LinearView l,SolverView s,const double* h,const double* g,QuadraticLine* lines){
    int ci=blockIdx.x*blockDim.x+threadIdx.x;if(ci<l.ncomponents)lines[ci]=lm_qp_line_at(l,s,h,g,ci);
}
// Exact difference of the same damped, conditionally minimized quadratic.
// Stable differences avoid subtracting two complete large merit totals.
__global__ void lm_qp_endpoint_change(LinearView l,SolverView s,const double* h,const double* g,const QuadraticLine* lines,double* out){
    int ci=blockIdx.x*blockDim.x+threadIdx.x;double change=0.,scale=0.;
    if(ci<l.ncomponents){const auto c=l.components[ci];const auto line=lines?lines[ci]:lm_qp_line_at(l,s,h,g,ci);
        change=line.a+.5*line.b;scale=fabs(line.a)+.5*fabs(line.b);
        if(c.local_count){int id=s.locals[c.local_begin];const double lo=s.delta_lower[id],hi=s.delta_upper[id];
            if(!(lo<=hi)||!finite_scalar(line.c)||!finite_scalar(line.e)||(lo!=hi&&(!(line.diagonal>0.)||!finite_scalar(line.diagonal))))change=INFINITY;
            else{const double u0=lo==hi?lo:fmax(lo,fmin(hi,-line.c/line.diagonal));
                const double u1=lo==hi?lo:fmax(lo,fmin(hi,-(line.c+line.e)/line.diagonal));
                const double du=u1-u0,x=line.e*u0,y=du==0.?0.:(line.c+line.e)*du,z=du==0.?0.:.5*line.diagonal*du*(u1+u0);
                change+=x+y+z;scale+=fabs(x)+fabs(y)+fabs(z);}}}
    change=block_reduce<0>(change);scale=block_reduce<0>(scale);if(!threadIdx.x){atomicAdd(out,change);atomicAdd(out+1,scale);}
}
__global__ void lm_qp_endpoint_damping(LinearView l,SolverView s,double* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;double value=0.;if(j<l.q)value=.5*s.scalars[0]*s.damping[j]*(s.step[j]-s.applied[j])*(s.step[j]+s.applied[j]);
    double scale=block_reduce<0>(fabs(value));value=block_reduce<0>(value);if(!threadIdx.x){atomicAdd(out,value);atomicAdd(out+1,scale);}
}
__global__ void lm_qp_line_coefficients(LinearView l,SolverView s,const QuadraticLine* lines,double alpha,double* out){
    int ci=blockIdx.x*blockDim.x+threadIdx.x;double slope=0.,curvature=0.,scale=0.;
    if(ci<l.ncomponents){auto line=lines[ci];auto c=l.components[ci];double local=0.;bool free=false;
        if(c.local_count){int id=s.locals[c.local_begin];double lo=s.delta_lower[id],hi=s.delta_upper[id];
            if(!(lo<=hi)||!finite_scalar(line.c)||(lo!=hi&&(!(line.diagonal>0)||!finite_scalar(line.diagonal))))slope=INFINITY;
            else{local=lo==hi?lo:fmax(lo,fmin(hi,-(line.c+alpha*line.e)/line.diagonal));free=local>lo&&local<hi;}}
        slope+=line.a+alpha*line.b+line.e*local;curvature=line.b-(free?line.e*line.e/line.diagonal:0.);scale=fabs(slope);}
    slope=block_reduce<0>(slope);curvature=block_reduce<0>(curvature);scale=block_reduce<0>(scale);
    if(!threadIdx.x){atomicAdd(out,slope);atomicAdd(out+1,curvature);atomicAdd(out+2,scale);}
}
__global__ void lm_qp_save_active(LinearView l,SolverView s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=s.nlocal)return;
    s.applied[l.q+i]=s.blocked[i]?(s.active_delta[i]==s.delta_lower[i]?1.:2.):0.;
}
__global__ void lm_qp_line_components(LinearView l,SolverView s,const double* h,const double* g,double alpha,double* out){
    int ci=blockIdx.x*blockDim.x+threadIdx.x;double slope=0.,curvature=0.,scale=0.;
    if(ci<l.ncomponents){auto c=l.components[ci];int q=c.q_count;double local=0.,bdir=0.,diagonal=1.;bool free=false;
        if(c.local_count==1){int id=s.locals[c.local_begin];double gradient=g[c.g+q];
            for(int j=0;j<q;++j){int k=l.columns[c.q_begin+j];double b=component_h(h,c,q,j);
                gradient+=b*(s.applied[k]+alpha*(s.step[k]-s.applied[k]));bdir+=b*(s.step[k]-s.applied[k]);}
            diagonal=component_h(h,c,q,q)+s.scalars[0]*s.damping[l.q+id];
            local=s.delta_lower[id]==s.delta_upper[id]?s.delta_lower[id]:fmax(s.delta_lower[id],fmin(s.delta_upper[id],-gradient/diagonal));
            free=local>s.delta_lower[id]&&local<s.delta_upper[id];
        }
        if(c.normal_rank==2){double value[2]{},direction[2]{};
            for(int j=0;j<q;++j){int k=l.columns[c.q_begin+j];double x=s.applied[k]+alpha*(s.step[k]-s.applied[k]),d=s.step[k]-s.applied[k];
                slope+=g[c.g+j]*d;for(int row=0;row<2;++row){double a=h[c.packed_h+size_t(row)*(c.normal_stride?c.normal_stride:c.dim)+j];value[row]+=a*x;direction[row]+=a*d;}}
            for(int row=0;row<2;++row){if(c.local_count)value[row]+=h[c.packed_h+size_t(row)*(c.normal_stride?c.normal_stride:c.dim)+q]*local;
                slope+=value[row]*direction[row];curvature+=direction[row]*direction[row];}
        }else{
            for(int i=0;i<q;++i){int ki=l.columns[c.q_begin+i];double di=s.step[ki]-s.applied[ki],gradient=g[c.g+i],along=0.;
                for(int j=0;j<q;++j){int kj=l.columns[c.q_begin+j];double a=component_h(h,c,i,j);
                    gradient+=a*(s.applied[kj]+alpha*(s.step[kj]-s.applied[kj]));along+=a*(s.step[kj]-s.applied[kj]);}
                if(c.local_count)gradient+=component_h(h,c,i,q)*local;slope+=gradient*di;curvature+=di*along;}
        }
        if(free)curvature-=bdir*bdir/diagonal;scale=fabs(slope);
    }
    slope=block_reduce<0>(slope);curvature=block_reduce<0>(curvature);scale=block_reduce<0>(scale);
    if(!threadIdx.x){atomicAdd(out,slope);atomicAdd(out+1,curvature);atomicAdd(out+2,scale);}
}
__global__ void lm_qp_line_damping(LinearView l,SolverView s,double alpha,double* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;double slope=0.,curvature=0.;
    if(j<l.q){double d=s.step[j]-s.applied[j],x=s.applied[j]+alpha*d,a=s.scalars[0]*s.damping[j];slope=a*x*d;curvature=a*d*d;}
    double scale=block_reduce<0>(fabs(slope));slope=block_reduce<0>(slope);curvature=block_reduce<0>(curvature);
    if(!threadIdx.x){atomicAdd(out,slope);atomicAdd(out+1,curvature);atomicAdd(out+2,scale);}
}
__global__ void lm_qp_line_apply(LinearView l,SolverView s,double alpha,double* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;double change=0.;if(j<l.q){double x=s.applied[j]+alpha*(s.step[j]-s.applied[j]);
        change=fabs(x-s.applied[j]);s.step[j]=s.applied[j]=x;}
    change=block_reduce<1>(change);if(!threadIdx.x)atomic_max_nonnegative(out+3,change);
}
__global__ void lm_qp_conditional_active(LinearView l,SolverView s,const double* h,const double* g,int* result){
    int ci=blockIdx.x*blockDim.x+threadIdx.x;if(ci>=l.ncomponents)return;auto c=l.components[ci];if(!c.local_count)return;
    if(c.local_count!=1){atomicAdd(result+1,1);return;}int id=s.locals[c.local_begin],q=c.q_count;double gradient=g[c.g+q];
    for(int j=0;j<q;++j)gradient+=component_h(h,c,q,j)*s.step[l.columns[c.q_begin+j]];
    const double diagonal=component_h(h,c,q,q)+s.scalars[0]*s.damping[l.q+id],lo=s.delta_lower[id],hi=s.delta_upper[id];
    if(!(lo<=hi)||(!finite_scalar(gradient))||(lo!=hi&&(!(diagonal>0)||!finite_scalar(diagonal)))){atomicAdd(result+1,1);return;}
    double x=lo==hi?lo:fmax(lo,fmin(hi,-gradient/diagonal));int code=x==lo?1:(x==hi?2:0);
    if(code!=int(s.applied[l.q+id]))atomicAdd(result,1);
    s.step[l.q+id]=x;s.blocked[id]=code!=0;s.active_delta[id]=code?x:0.;
}
__global__ void lm_qp_prior_endpoint_change(LinearView l,SolverView s,double* out){
    int m=blockIdx.x*blockDim.x+threadIdx.x;double change=0.,scale=0.;
    if(m<l.npriors){
        const auto pr=l.priors[m];double x0=0.,d=0.;
        for(int a=0;a<pr.col_count;++a){
            const int col=l.prior_columns[pr.col_begin+a];const double j=l.prior_jac[pr.jac_offset+a];
            x0+=j*s.applied[col];d+=j*(s.step[col]-s.applied[col]);
        }
        const double r=l.prior_stats[3*size_t(m)],gamma=l.prior_stats[3*size_t(m)+1];
        const double la=gamma*(r+x0)*d,lb=gamma*d*d;
        change=la+.5*lb;scale=fabs(la)+.5*fabs(lb);
    }
    change=block_reduce<0>(change);scale=block_reduce<0>(scale);
    if(!threadIdx.x){atomicAdd(out,change);atomicAdd(out+1,scale);}
}
__global__ void lm_qp_prior_line(LinearView l,SolverView s,double alpha,double* out){
    int m=blockIdx.x*blockDim.x+threadIdx.x;double slope=0.,curvature=0.,scale=0.;
    if(m<l.npriors){
        const auto pr=l.priors[m];double x=0.,d=0.;
        for(int a=0;a<pr.col_count;++a){
            const int col=l.prior_columns[pr.col_begin+a];const double j=l.prior_jac[pr.jac_offset+a];
            const double dk=s.step[col]-s.applied[col];
            x+=j*(s.applied[col]+alpha*dk);d+=j*dk;
        }
        const double r=l.prior_stats[3*size_t(m)],gamma=l.prior_stats[3*size_t(m)+1];
        slope=gamma*(r+x)*d;curvature=gamma*d*d;scale=fabs(slope);
    }
    slope=block_reduce<0>(slope);curvature=block_reduce<0>(curvature);scale=block_reduce<0>(scale);
    if(!threadIdx.x){atomicAdd(out,slope);atomicAdd(out+1,curvature);atomicAdd(out+2,scale);}
}
