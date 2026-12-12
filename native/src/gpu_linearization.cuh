/* Resident sparse factor plan. A row stores only directions reachable through
 * its declared RS support. A connected station component uses their union.
 * Correlation groups and shared material stations are never split. */
struct GroupPlan {int begin,count,rank,weight,component;size_t white;};
struct ComponentPlan {
    int local_begin,local_count,group_begin,group_count,dim;
    size_t h,g;int q_begin,q_count;size_t scatter,packed_h;
    int normal_rank=0,normal_stride=0;
};
struct RowPlan {int begin,count;size_t jac;int stride=0,stored=0;};
RS_HD inline int row_jac_stride(const RowPlan& r){return r.stride?r.stride:r.count+1;}
struct ColumnPattern {int begin,count;size_t scatter;};
struct ComponentTile {int begin,count,q_begin,q_count;size_t scatter;};
inline void cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline size_t checked_product(size_t a,size_t b){
    if(b&&a>std::numeric_limits<size_t>::max()/b)throw std::invalid_argument("native sparse size overflow");
    return a*b;
}
template<class T> struct DeviceBuffer {
    T* data=nullptr;size_t count=0;
    ~DeviceBuffer(){cudaFree(data);}
    void allocate(size_t n){count=n;if(n)cuda_check(cudaMalloc(&data,checked_product(n,sizeof(T))));}
    void upload(const std::vector<T>& v,cudaStream_t stream){allocate(v.size());if(count)cuda_check(cudaMemcpyAsync(data,v.data(),bytes(),cudaMemcpyHostToDevice,stream));}
    size_t bytes()const{return count*sizeof(T);}
};
// Positive reductions use bitwise IEEE ordering. All public summaries are FP64.
__device__ inline void atomic_max_nonnegative(double* p,double x){atomicMax(reinterpret_cast<unsigned long long*>(p),__double_as_longlong(x));}
__device__ inline void atomic_min_nonnegative(double* p,double x){atomicMin(reinterpret_cast<unsigned long long*>(p),__double_as_longlong(x));}
template<int Op> __device__ double block_reduce(double value){
    __shared__ double work[128];int t=threadIdx.x;work[t]=value;__syncthreads();
    for(int d=blockDim.x/2;d;d/=2){if(t<d){if constexpr(Op==0)work[t]+=work[t+d];else if constexpr(Op==1)work[t]=fmax(work[t],work[t+d]);else work[t]=fmin(work[t],work[t+d]);}__syncthreads();}
    double result=work[0];__syncthreads();return result;
}
// Exact nonzero support and values for repeated derivatives/state updates.
// Dense compatibility inputs retain their original order and all nonzeros.
struct DirectionRowMap { const int* offsets=nullptr; const int* columns=nullptr;const double* values=nullptr; };
RS_HD inline double direction_value(const double* dense,int q,size_t row,int column,DirectionRowMap map){
    if(dense)return dense[row*size_t(q)+column];
    int lo=map.offsets[row],hi=map.offsets[row+1];
    while(lo<hi){int mid=lo+(hi-lo)/2;if(map.columns[mid]<column)lo=mid+1;else hi=mid;}
    return lo<map.offsets[row+1]&&map.columns[lo]==column?map.values[lo]:0.;
}
RS_HD inline double direction_row_dot(const double* dense,int q,size_t row,DirectionRowMap map,const double* step,double alpha){
    double value=0.;
    if(map.offsets){for(int k=map.offsets[row];k<map.offsets[row+1];++k){int j=map.columns[k];value+=(map.values?map.values[k]:dense[row*size_t(q)+j])*(alpha*step[j]);}}
    else for(int j=0;j<q;++j)value+=dense[row*size_t(q)+j]*(alpha*step[j]);
    return value;
}
struct DirectionRowPlan {
    std::vector<int> offsets,columns;std::vector<double> values;DeviceBuffer<int> d_offsets,d_columns;DeviceBuffer<double> d_values;
    void prepare(const std::vector<double>& dense,int q,bool compress=false){
        if(dense.empty())return;offsets.push_back(0);
        for(size_t row=0;row<dense.size()/q;++row){
            for(int j=0;j<q;++j)if(dense[row*size_t(q)+j]!=0.){columns.push_back(j);if(compress)values.push_back(dense[row*size_t(q)+j]);}
            if(columns.size()>size_t(std::numeric_limits<int>::max()))throw std::invalid_argument("direction map exceeds int32 support");
            offsets.push_back(int(columns.size()));
        }
    }
    void prepare_sparse(size_t rows,int q,const double* data,size_t nnz,const int* starts,size_t ns,const int* cols,size_t nc){
        if(ns!=rows+1||!starts||starts[0]!=0||nnz!=nc||nnz>size_t(std::numeric_limits<int>::max())||starts[rows]!=int(nnz)||(nnz&&(!cols||!data)))throw std::invalid_argument("invalid sparse motion direction shape");
        for(size_t i=0;i<rows;++i){
            if(starts[i]<0||starts[i]>starts[i+1]||size_t(starts[i+1])>nnz)throw std::invalid_argument("invalid sparse motion row offsets");
            int previous=-1;for(int k=starts[i];k<starts[i+1];++k){if(cols[k]<=previous||cols[k]>=q||!finite_scalar(data[k])||data[k]==0.)throw std::invalid_argument("sparse motion values/columns must be finite, nonzero and strictly ordered");previous=cols[k];}}
        offsets.assign(starts,starts+ns);if(nnz){columns.assign(cols,cols+nnz);values.assign(data,data+nnz);}
    }
    void upload(cudaStream_t stream){d_offsets.upload(offsets,stream);d_columns.upload(columns,stream);d_values.upload(values,stream);}
    DirectionRowMap host()const{return {offsets.empty()?nullptr:offsets.data(),columns.data(),values.empty()?nullptr:values.data()};}
    DirectionRowMap device()const{return {d_offsets.data,d_columns.data,d_values.data};}
    size_t bytes()const{return sizeof(int)*(offsets.size()+columns.size())+sizeof(double)*values.size();}
};
struct LinearView {
    const GroupPlan* groups;const ComponentPlan* components;const RowPlan* row_plan;
    const int *members,*component_groups,*row_local,*row_local_column,*columns,*scatter,*csr_offsets,*csr_columns;
    const double *directions,*scales,*weights;
    int q,ng,ncomponents;size_t nnz;double delta;
    const double *rig_directions=nullptr,*rig_lower=nullptr,*rig_upper=nullptr;double* rig_tangents=nullptr;double max_readout=0.;
    const double *scene_directions=nullptr,*scene_lower=nullptr,*scene_upper=nullptr;BoardCourseValue<LocalJet>* scene_courses=nullptr;const int* scene_active=nullptr;const int* scene_chart=nullptr;const double* scene_steps=nullptr;int mount_side=0;int* local_sides=nullptr;
    CameraEnvelope envelope{};
    const CameraEnvelope* camera_envelopes=nullptr;const int* mount_sides=nullptr;
    bool pixel_residuals=false;
    DirectionRowMap motion_rows{},rig_rows{},scene_rows{};
    bool scene_chain=true;
    const int *primitive_offsets=nullptr,*primitive_columns=nullptr,*primitive_paths=nullptr;
    const ScenePrimitive<LocalJet>* primitive_directions=nullptr;
    const ComponentTile* tiles=nullptr;const int* tile_components=nullptr;int ntiles=0;
    bool unified_rows=false;
    const int *ice_relation_offsets=nullptr,*ice_relation_columns=nullptr;
    const PriorSpec* priors=nullptr;
    const int *prior_columns=nullptr,*prior_scatter=nullptr;
    double *prior_jac=nullptr,*prior_stats=nullptr;
    int npriors=0;
};
RS_HD inline LinearView camera_linear_view(LinearView l,size_t nr,size_t camera){
    if(l.rig_directions)l.rig_directions+=camera*(nr==43?31:27)*l.q;
    if(l.rig_rows.offsets)l.rig_rows.offsets+=camera*(nr==43?31:27);
    if(l.rig_tangents)l.rig_tangents+=camera*38*l.q;
    if(l.rig_lower)l.rig_lower+=camera*nr;if(l.rig_upper)l.rig_upper+=camera*nr;
    if(l.camera_envelopes)l.envelope=l.camera_envelopes[camera];
    if(l.mount_sides)l.mount_side=l.mount_sides[camera];
    return l;
}
RS_HD inline int column_position(const int* columns,int begin,int count,int value){
    int lo=0,hi=count;while(lo<hi){int m=lo+(hi-lo)/2;if(columns[begin+m]<value)lo=m+1;else hi=m;}
    return lo<count&&columns[begin+lo]==value?lo:-1;
}
RS_HD inline size_t upper_index(int n,int i,int j){return size_t(i)*n-size_t(i)*(i-1)/2+j-i;}
// A single two-dimensional observation contributes two whitened Jacobian rows.
// Their outer products, after robust weighting, give its entire normal matrix.
RS_HD inline double component_h(const double* h,const ComponentPlan& c,int i,int j){
    if(c.normal_rank==2){const double* a=h+c.packed_h;const int stride=c.normal_stride?c.normal_stride:c.dim;return a[i]*a[j]+a[stride+i]*a[stride+j];}
    return h[c.packed_h+(i<=j?upper_index(c.dim,i,j):upper_index(c.dim,j,i))];
}
RS_HD inline ScenePrimitive<LocalJet> scene_primitive_direction(const View& v,const LinearView& l,int path,int column){
    ScenePrimitive<LocalJet> result;LocalJet board[6],layout[ice_lane_centre_layout_size];
    for(int k=0;k<6;++k)board[k]={v.board[k],l.scene_directions[size_t(k)*l.q+column]};
    for(size_t k=0;k<v.nl;++k)layout[k]={v.layout[k],l.scene_directions[(6+k)*l.q+column]};
    int code=v.scene_paths[path].code;result.status=shared_entity_definition(board,6,layout,v.nl,code,result.kind,result.parameters,
        (v.nl>=35&&(code==410||code==411))?8:6,v.options,false);return result;
}
__global__ void scene_primitive_direction_kernel(View v,LinearView l,size_t count,ScenePrimitive<LocalJet>* values){
    size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(k<count)values[k]=scene_primitive_direction(v,l,l.primitive_paths[k],l.primitive_columns[k]);
}
RS_HD inline Status cached_scene_direction(const View& v,const LinearView& l,size_t row,int q,double station,Vec3& dx){
    if(l.primitive_offsets&&v.scene_paths[v.codes[row]].type==1){int path=v.codes[row],begin=l.primitive_offsets[path],count=l.primitive_offsets[path+1]-begin;
        int k=column_position(l.primitive_columns,begin,count,q);
        if(k>=0){const auto& p=l.primitive_directions[begin+k];if(p.status!=Status::ok)return p.status;
            double s=station;
            if(v.periodic_circles&&p.kind==1&&finite_scalar(s)&&std::abs((primal(p.parameters[5])-primal(p.parameters[4]))-2.*pi)<=1e-9)
                s-=std::floor(s);
            auto value=sample_planar_primitive(p.kind,p.parameters,LocalJet(s));dx={value.x.v,value.y.v,value.z.v};
            return finite(value)?Status::ok:Status::nonfinite;}}
    return scene_geometry_direction(v,row,l.scene_directions,l.q,q,l.scene_courses,dx,station);
}
RS_HD inline void linearize_row(const View& source,const LinearView& plan,size_t row,double* output,int* status,double* jac,bool forward_ready=false){
    const auto camera=row_camera(source,row);const auto v=camera_view(source,camera);const auto l=camera_linear_view(plan,source.nr,camera);
    const auto rp=l.row_plan[row];int width=rp.stride?rp.stored:rp.count+1,stride=row_jac_stride(rp);
    double resolved[2];
    if(forward_ready&&!(v.profile_enabled&&v.profile_ids&&v.profile_ids[row]>=0)){resolved[0]=v.stations[row];resolved[1]=NAN;}
    else evaluate_row(v,row,output,status,resolved);
    for(int d=0;d<2;++d)for(int j=0;j<width;++j)jac[d*stride+j]=std::numeric_limits<double>::quiet_NaN();
    if(*status)return;
    Vec3 xyz{},tangent{};auto st=geometry_at(v,row,resolved[0],xyz,tangent);
    if(st!=Status::ok){*status=static_cast<int>(st);return;}
    MotionProjection root{{output[3],output[4]},output[5],output[6],output[7],output[8]};
    double partials[8],weights[4];int cell;
    st=motion_point_partials(motion_rig(v.rig,v.nr==43?v.rig+38:nullptr),{v.controls,v.nc,v.first,v.dt},v.height,xyz,tangent,v.times[row],root,partials,cell,weights);
    if(st!=Status::ok){*status=static_cast<int>(st);return;}
    for(int d=0;d<2;++d){
        for(int j=0;j<rp.count;++j){int q=l.columns[rp.begin+j];double total=0.;
            for(int channel=0;channel<3;++channel){double basis=0.;
                for(int k=0;k<4;++k)basis+=weights[k]*direction_value(l.directions,l.q,3*size_t(cell-1+k)+channel,q,l.motion_rows);
                total+=partials[4*d+channel]*basis;}
            jac[d*stride+j]=total;
        }
        if(width>rp.count)jac[d*stride+rp.count]=l.row_local[row]<0?0.:partials[4*d+3]*l.scales[l.row_local[row]];
    }
    if(l.rig_directions||l.scene_directions){
        double scene_jac[6];bool scene_jac_ready=false;
        for(int j=0;j<rp.count;++j){int q=l.columns[rp.begin+j];bool active=false,rig_active=false;Vec3 dx{};
            if(l.rig_directions)for(int k=0;k<(v.nr==43?31:27);++k)rig_active|=l.rig_directions[size_t(k)*l.q+q]!=0.;
            active=rig_active;
            if(l.scene_directions&&l.scene_active[q]){
                st=cached_scene_direction(v,l,row,q,resolved[0],dx);
                if(st!=Status::ok){*status=static_cast<int>(st);return;}
                active|=dx.x!=0||dx.y!=0||dx.z!=0;
            }
            if(!active)continue;
            double value[2];
            if(l.scene_chain&&!rig_active){
                if(!scene_jac_ready){st=motion_scene_partials(motion_rig(v.rig,v.nr==43?v.rig+38:nullptr),{v.controls,v.nc,v.first,v.dt},v.height,xyz,v.times[row],root,partials,scene_jac);
                    if(st!=Status::ok){*status=static_cast<int>(st);return;}scene_jac_ready=true;}
                for(int d=0;d<2;++d)value[d]=scene_jac[3*d]*dx.x+scene_jac[3*d+1]*dx.y+scene_jac[3*d+2]*dx.z;
            }else st=motion_rig_projection_direction(v.rig,l.rig_tangents,l.q,q,{v.controls,v.nc,v.first,v.dt},v.height,xyz,v.times[row],root,partials,value,dx,v.nr==43?v.rig+38:nullptr,(v.nr==43&&l.rig_directions)?l.rig_directions+size_t(27)*l.q:nullptr);
            if(st!=Status::ok){*status=static_cast<int>(st);return;}
            for(int d=0;d<2;++d)jac[d*stride+j]+=value[d];
        }
    }
    if(v.profile_enabled&&v.profile_ids&&v.profile_ids[row]>=0){
        Vec2 uv{},qt{};st=profile_value(v.profiles+17*v.profile_ids[row],resolved[1],uv,qt);
        if(st!=Status::ok){*status=static_cast<int>(st);return;}
        double denominator=qt.y*partials[3]-qt.x*partials[7];
        if(std::abs(denominator)<1e-14){*status=static_cast<int>(Status::degenerate);return;}
        for(int j=0;j<rp.count;++j){double ds=-(qt.y*jac[j]-qt.x*jac[stride+j])/denominator;
            jac[j]+=partials[3]*ds;jac[stride+j]+=partials[7]*ds;}
        if(width>rp.count)jac[rp.count]=jac[stride+rp.count]=0.;
    }
    if(!finite_array(jac,width)||!finite_array(jac+stride,width))*status=static_cast<int>(Status::nonfinite);
}
RS_HD inline double whiten_element(const LinearView& l,int gi,int k,int col,const double* output,const double* jac){
    const auto g=l.groups[gi];const auto c=l.components[g.component];double sum=0.;
    if(l.pixel_residuals){
        // One actual UV contributes its two raw pixel components. No source
        // covariance, confidence, group compression, or error allowance.
        int row=l.members[g.begin];const auto rp=l.row_plan[row];
        if(col==0)return output[11*size_t(row)+9+k];
        int pos=-1;
        if(col<=c.q_count)pos=column_position(l.columns,rp.begin,rp.count,l.columns[c.q_begin+col-1]);
        else if(l.row_local_column[row]==col-c.q_count-1)pos=rp.count;
        return pos<0?0.:jac[rp.jac+k*row_jac_stride(rp)+pos];
    }
    for(int j=0;j<g.count;++j){int row=l.members[g.begin+j];const auto rp=l.row_plan[row];
        int pos=-1;
        if(col>0&&col<=c.q_count)pos=column_position(l.columns,rp.begin,rp.count,l.columns[c.q_begin+col-1]);
        else if(col>c.q_count&&l.row_local_column[row]==col-c.q_count-1)pos=rp.count;
        for(int d=0;d<2;++d){double value=col==0?output[11*size_t(row)+9+d]:(pos<0?0.:jac[rp.jac+d*row_jac_stride(rp)+pos]);
            sum+=l.weights[size_t(g.weight)+size_t(k)*2*g.count+2*j+d]*value;}
    }
    return sum;
}
RS_HD inline void group_loss(const LinearView& l,int gi,const double* white,double* stats){
    const auto g=l.groups[gi];int dim=l.components[g.component].dim;double s=0.;
    for(int k=0;k<g.rank;++k){double r=white[g.white+size_t(k)*(dim+1)];s+=r*r;}
    double weight=1.,rho=s;
    if(g.rank==0){weight=0.;rho=0.;}
    else if(!l.pixel_residuals&&s>g.rank*l.delta*l.delta){double rms=std::sqrt(s/g.rank);weight=l.delta/rms;rho=g.rank*(2*l.delta*rms-l.delta*l.delta);}
    stats[0]=s;stats[1]=weight;stats[2]=.5*rho;
}
RS_HD inline double block_element(const LinearView& l,int ci,int row,int col,bool gradient,const double* white,const double* stats){
    const auto c=l.components[ci];double sum=0.;
    for(int j=0;j<c.group_count;++j){int gi=l.component_groups[c.group_begin+j];auto g=l.groups[gi];double weight=stats[3*size_t(gi)+1];
        for(int k=0;k<g.rank;++k){const double* w=white+g.white+size_t(k)*(c.dim+1);sum+=weight*w[row+1]*w[gradient?0:col+1];}}
    return sum;
}
// At an intrinsic polygon/warp kink use the admissible one-sided analytic
// tangent. Full original W and robust group weights select descent, including
// shared material stations across rows. A local kink minimum is active only
// for this linearization and is reconsidered after every global update.
RS_HD bool corner_tangents(const View& source,const LinearView& l,int row,const double* output,double* left,double* right){
    const auto v=row_camera_view(source,size_t(row));
    double lo,hi;bool corner;if(!station_piece(v,row,v.stations[row],lo,hi,corner)||!corner)return false;
    double e=std::min(256*std::numeric_limits<double>::epsilon()*(1+fabs(v.stations[row])),.25*std::min(v.stations[row]-lo,hi-v.stations[row]));
    if(!(e>0))return false;Vec3 x=load3(output+11*size_t(row)),unused{},tangent{};
    MotionProjection root{{output[11*size_t(row)+3],output[11*size_t(row)+4]},output[11*size_t(row)+5],output[11*size_t(row)+6],output[11*size_t(row)+7],output[11*size_t(row)+8]};
    for(int side=0;side<2;++side){if(geometry_at(v,row,v.stations[row]+(side?e:-e),unused,tangent)!=Status::ok)return false;
        double partials[8],basis[4];int cell;if(motion_point_partials(motion_rig(v.rig,v.nr==43?v.rig+38:nullptr),{v.controls,v.nc,v.first,v.dt},v.height,x,tangent,v.times[row],root,partials,cell,basis)!=Status::ok)return false;
        double* a=side?right:left;a[0]=partials[3]*l.scales[l.row_local[row]];a[1]=partials[7]*l.scales[l.row_local[row]];}
    return true;
}
RS_HD void choose_corner_station(const View& v,const LinearView& l,int ci,int a,const double* output,double* jac,const double* white,const double* stats){
    auto c=l.components[ci];int id=-1,representative=-1;
    for(int j=0;j<c.group_count&&id<0;++j){auto g=l.groups[l.component_groups[c.group_begin+j]];for(int k=0;k<g.count;++k){int row=l.members[g.begin+k];if(l.row_local_column[row]==a){id=l.row_local[row];representative=row;break;}}}
    if(id<0)return;l.local_sides[id]=0;double check_l[2],check_r[2];if(!corner_tangents(v,l,representative,output,check_l,check_r))return;
    double gl=0.,gr=0.,nl=0.,nr=0.;
    for(int j=0;j<c.group_count;++j){int gi=l.component_groups[c.group_begin+j];auto g=l.groups[gi];double weight=stats[3*size_t(gi)+1];
        for(int member=0;member<g.count;++member){int row=l.members[g.begin+member];if(l.row_local[row]!=id)continue;double left[2],right[2];if(!corner_tangents(v,l,row,output,left,right))return;
            for(int d=0;d<2;++d){double cotangent=0.;
                if(l.pixel_residuals)cotangent=white[g.white+size_t(d)*(c.dim+1)];
                else for(int k=0;k<g.rank;++k)cotangent+=l.weights[size_t(g.weight)+size_t(k)*2*g.count+2*member+d]*white[g.white+size_t(k)*(c.dim+1)];
                gl+=weight*cotangent*left[d];gr+=weight*cotangent*right[d];nl+=left[d]*left[d];nr+=right[d]*right[d];}}
    }
    double ml=gl>0?gl/std::sqrt(std::max(nl,1e-300)):0.,mr=gr<0?-gr/std::sqrt(std::max(nr,1e-300)):0.;
    int side=ml==0&&mr==0?2:(ml>mr?-1:1);l.local_sides[id]=side;
    for(int j=0;j<c.group_count;++j){auto g=l.groups[l.component_groups[c.group_begin+j]];for(int k=0;k<g.count;++k){int row=l.members[g.begin+k];if(l.row_local[row]!=id)continue;
        double left[2],right[2];if(!corner_tangents(v,l,row,output,left,right))continue;auto rp=l.row_plan[row];for(int d=0;d<2;++d)jac[rp.jac+d*row_jac_stride(rp)+rp.count]=side==2?0.:(side<0?left[d]:right[d]);}}
}
__global__ void corner_station_kernel(View v,LinearView l,const double* output,double* jac,const double* white,const double* stats){
    int ci=blockIdx.x;auto c=l.components[ci];for(int a=threadIdx.x;a<c.local_count;a+=blockDim.x)choose_corner_station(v,l,ci,a,output,jac,white,stats);
}
__global__ void scene_direction_kernel(View v,LinearView l){
    int q=blockIdx.x*blockDim.x+threadIdx.x;if(q<l.q)scene_chart_direction(v.scene_values,v.nscene,l.scene_chart,l.scene_steps,l.q,q,const_cast<double*>(l.scene_directions));
}
__global__ void scene_course_kernel(View v,LinearView l){
    int k=threadIdx.x;if(k>=6)return;LocalJet b[6];for(int j=0;j<6;++j)b[j]={v.board[j],j==k?1.:0.};
    l.scene_courses[k]=BoardCourseValue<LocalJet>({b[0],b[1],b[2],b[3],b[4],b[5]});
}
__global__ void rig_tangent_kernel(View v,LinearView l){
    int q=blockIdx.x*blockDim.x+threadIdx.x;if(q<l.q)for(size_t camera=0;camera<v.nrig;++camera){auto cv=camera_view(v,camera);auto cl=camera_linear_view(l,v.nr,camera);motion_rig_tangent(cv.rig,cl.rig_directions,l.q,q,cl.rig_tangents);}
}
__global__ void linearize_kernel(View v,LinearView l,double* output,int* status,double* jac,bool forward_ready=false){
    size_t row=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(row<v.n)linearize_row(v,l,row,output+11*row,status+row,jac+l.row_plan[row].jac,forward_ready);
}
__global__ void whiten_kernel(LinearView l,const double* output,const double* jac,double* white){
    int gi=blockIdx.x;auto g=l.groups[gi];int dim=l.components[g.component].dim;
    for(size_t i=threadIdx.x;i<size_t(g.rank)*(dim+1);i+=blockDim.x)white[g.white+i]=whiten_element(l,gi,int(i/(dim+1)),int(i%(dim+1)),output,jac);
}
__global__ void raw_residual_kernel(LinearView l,const double* output,double* white){
    int gi=blockIdx.x*blockDim.x+threadIdx.x;if(gi>=l.ng)return;auto g=l.groups[gi];auto c=l.components[g.component];int row=l.members[g.begin];
    white[g.white]=output[11*size_t(row)+9];white[g.white+c.dim+1]=output[11*size_t(row)+10];
}
// Corner selection changes only local station columns; r, q and IRLS stay fixed.
__global__ void whiten_corner_locals_kernel(LinearView l,const double* output,const double* jac,double* white){
    int gi=blockIdx.x;auto g=l.groups[gi];auto c=l.components[g.component];
    for(int a=threadIdx.x;a<c.local_count;a+=blockDim.x){bool changed=false;
        for(int k=0;k<g.count;++k){int row=l.members[g.begin+k];if(l.row_local_column[row]==a&&l.local_sides[l.row_local[row]]!=0){changed=true;break;}}
        if(changed)for(int k=0;k<g.rank;++k)white[g.white+size_t(k)*(c.dim+1)+c.q_count+1+a]=whiten_element(l,gi,k,c.q_count+1+a,output,jac);
    }
}
__global__ void loss_kernel(LinearView l,const double* white,double* stats){int gi=blockIdx.x*blockDim.x+threadIdx.x;if(gi<l.ng)group_loss(l,gi,white,stats+3*size_t(gi));}
__global__ void block_kernel(LinearView l,const double* white,const double* stats,double* h,double* gradient){
    int ci=blockIdx.x;auto c=l.components[ci];size_t square=size_t(c.dim)*c.dim;
    if(c.normal_rank==2){int gi=l.component_groups[c.group_begin];auto g=l.groups[gi];
        double scale=std::sqrt(stats[3*size_t(gi)+1]);
        for(int i=threadIdx.x;i<c.dim;i+=blockDim.x){
            if(!c.normal_stride){h[c.packed_h+i]=scale*white[g.white+1+i];h[c.packed_h+c.dim+i]=scale*white[g.white+c.dim+2+i];}
            gradient[c.g+i]=block_element(l,ci,i,0,true,white,stats);}
        return;}
    for(size_t i=threadIdx.x;i<square+c.dim;i+=blockDim.x){
        if(i<square){int row=int(i/c.dim),col=int(i%c.dim);if(col>=row)
            h[c.packed_h+upper_index(c.dim,row,col)]=block_element(l,ci,row,col,false,white,stats);}
        else gradient[c.g+i-square]=block_element(l,ci,int(i-square),0,true,white,stats);}
}
__global__ void shared_kernel(LinearView l,const double* h,const double* gradient,double* shared){
    auto c=l.components[blockIdx.x];int n=c.q_count;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)atomicAdd(shared+l.nnz+l.columns[c.q_begin+i],gradient[c.g+i]);
    for(size_t k=threadIdx.x;k<size_t(n)*n;k+=blockDim.x){int i=int(k/n),j=int(k%n);if(j>=i)
        atomicAdd(shared+l.scatter[c.scatter+upper_index(n,i,j)],component_h(h,c,i,j));}
}
__device__ inline double component_warp_sum(double value){
    for(int offset=16;offset;offset/=2)value+=__shfl_down_sync(0xffffffffu,value,offset);return value;
}
// A tile shares one exact column/scatter pattern. Reduce 32 raw factors before
// a single FP64 atomic per coefficient; no N*k*k temporary matrix is formed.
__global__ void shared_tiled_kernel(LinearView l,const double* h,const double* gradient,double* shared){
    auto tile=l.tiles[blockIdx.x];int lane=threadIdx.x&31,warp=threadIdx.x>>5,q=tile.q_count;
    ComponentPlan c{};if(lane<tile.count)c=l.components[l.tile_components[tile.begin+lane]];
    for(size_t k=warp;k<size_t(q)*q+q;k+=4){double value=0.;size_t destination;
        if(k<size_t(q)*q){int i=int(k/q),j=int(k%q);if(j<i)continue;
            if(lane<tile.count)value=component_h(h,c,i,j);destination=l.scatter[tile.scatter+upper_index(q,i,j)];}
        else{int i=int(k-size_t(q)*q);if(lane<tile.count)value=gradient[c.g+i];destination=l.nnz+l.columns[tile.q_begin+i];}
        value=component_warp_sum(value);if(!lane)atomicAdd(shared+destination,value);}
}
RS_HD inline double prior_value(const View& v,const PriorSpec& pr){
    double sum=0.;
    for(int t=0;t<8;++t){
        const int idx=pr.indices[t];if(idx<0||pr.coeffs[t]==0.)continue;
        const double x=pr.kind==0?v.controls[idx]:(pr.kind==1?v.rig[idx]:v.scene_values[idx]);
        sum+=pr.coeffs[t]*x;
    }
    return pr.weight*(sum-pr.target);
}
RS_HD inline double prior_column_derivative(const View& v,const LinearView& l,const PriorSpec& pr,int col){
    double sum=0.;
    for(int t=0;t<8;++t){
        const int idx=pr.indices[t];const double c=pr.coeffs[t];
        if(idx<0||c==0.)continue;
        double dx=0.;
        if(pr.kind==0)dx=direction_value(l.directions,l.q,size_t(idx),col,l.motion_rows);
        else if(pr.kind==1){
            if(l.rig_directions){
                const size_t camera=size_t(idx)/v.nr,slot=size_t(idx)%v.nr;
                const auto cl=camera_linear_view(l,v.nr,camera);
                if(slot<38)dx=cl.rig_tangents[slot*size_t(l.q)+col];
                else if(slot>=39&&v.nr==43)dx=cl.rig_directions[size_t(27+slot-39)*l.q+col];
            }
        }else if(l.scene_directions)dx=l.scene_directions[size_t(idx)*l.q+col];
        sum+=c*dx;
    }
    return pr.weight*sum;
}
RS_HD inline void prior_loss_eval(double r,double delta,double& gamma,double& loss){
    const double a=fabs(r);
    if(delta>0.&&a>delta){gamma=delta/a;loss=delta*a-.5*delta*delta;}
    else{gamma=1.;loss=.5*r*r;}
}
RS_HD inline void prior_linearize_one(const View& v,const LinearView& l,int m){
    const auto pr=l.priors[m];
    const double r=prior_value(v,pr);
    double gamma=1.,loss=0.;prior_loss_eval(r,pr.huber_delta,gamma,loss);
    l.prior_stats[3*size_t(m)]=r;l.prior_stats[3*size_t(m)+1]=gamma;l.prior_stats[3*size_t(m)+2]=loss;
    for(int a=0;a<pr.col_count;++a){
        const int col=l.prior_columns[pr.col_begin+a];
        l.prior_jac[pr.jac_offset+a]=prior_column_derivative(v,l,pr,col);
    }
}
__global__ void prior_linearize_kernel(View v,LinearView l){
    int m=int(size_t(blockIdx.x)*blockDim.x+threadIdx.x);
    if(m<l.npriors)prior_linearize_one(v,l,m);
}
__global__ void prior_shared_kernel(LinearView l,double* shared){
    int m=int(size_t(blockIdx.x)*blockDim.x+threadIdx.x);
    if(m>=l.npriors)return;
    const auto pr=l.priors[m];const int cnt=pr.col_count;
    const double r=l.prior_stats[3*size_t(m)],gamma=l.prior_stats[3*size_t(m)+1];
    for(int a=0;a<cnt;++a){
        const double ja=l.prior_jac[pr.jac_offset+a];
        atomicAdd(shared+l.nnz+l.prior_columns[pr.col_begin+a],gamma*ja*r);
        for(int b=a;b<cnt;++b){
            const double jb=l.prior_jac[pr.jac_offset+b];
            atomicAdd(shared+l.prior_scatter[pr.scatter_offset+upper_index(cnt,a,b)],gamma*ja*jb);
        }
    }
}
__global__ void summary_kernel(size_t n,const int* statuses,int ng,const double* stats,int npriors,const double* prior_stats,double* summary){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    double pr_bad=0.,pr_quad=0.,pr_loss=0.,pr_down=0.;
    if(i<size_t(npriors)){
        const double r=prior_stats[3*i],gamma=prior_stats[3*i+1],loss=prior_stats[3*i+2];
        pr_bad=(!finite_scalar(r)||!finite_scalar(gamma)||!finite_scalar(loss))?1.:0.;
        pr_quad=.5*r*r;pr_loss=loss;pr_down=gamma<1.?1.:0.;
    }
    double a=block_reduce<0>((i<n&&statuses[i]?1.:0.)+pr_bad);
    double b=block_reduce<0>((i<size_t(ng)?.5*stats[3*i]:0.)+pr_quad);
    double c=block_reduce<0>((i<size_t(ng)?stats[3*i+2]:0.)+pr_loss);
    double d=block_reduce<0>((i<size_t(ng)&&stats[3*i+1]<1.?1.:0.)+pr_down);
    if(!threadIdx.x){atomicAdd(summary,a);atomicAdd(summary+1,b);atomicAdd(summary+2,c);atomicAdd(summary+3,d);}
}
struct Linearization {
    std::vector<ComponentTile> tiles;std::vector<int> tile_components;
    DeviceBuffer<ComponentTile> d_tiles;DeviceBuffer<int> d_tile_components;
    std::vector<ScenePrimitive<double>> primitives;std::vector<ScenePrimitive<LocalJet>> primitive_directions;
    std::vector<int> primitive_offsets,primitive_columns,primitive_paths;
    DeviceBuffer<ScenePrimitive<double>> d_primitives;DeviceBuffer<ScenePrimitive<LocalJet>> d_primitive_directions;
    DeviceBuffer<int> d_primitive_offsets,d_primitive_columns,d_primitive_paths;
    std::vector<double> directions,weights,scales,rig_directions,rig_tangents,rig_lower,rig_upper;
    DeviceBuffer<double> d_rig_directions,d_rig_tangents,d_rig_lower,d_rig_upper;
    DirectionRowPlan motion_rows,rig_rows,scene_rows;
    std::vector<double> scene_directions,scene_lower,scene_upper;std::vector<BoardCourseValue<LocalJet>> scene_courses;std::vector<int> scene_active,scene_chart;DeviceBuffer<int> d_scene_active,d_scene_chart;std::vector<double> scene_effective;DeviceBuffer<double> d_scene_effective;
    std::vector<int> ice_relation_offsets,ice_relation_columns;DeviceBuffer<int> d_ice_relation_offsets,d_ice_relation_columns;
    std::vector<PriorSpec> priors;std::vector<int> prior_columns,prior_scatter;std::vector<double> cpu_prior_jac,cpu_prior_stats;
    DeviceBuffer<PriorSpec> d_priors;DeviceBuffer<int> d_prior_columns,d_prior_scatter;DeviceBuffer<double> d_prior_jac,d_prior_stats;
    size_t prior_jac_count=0;
    DeviceBuffer<double> d_scene_directions,d_scene_lower,d_scene_upper;DeviceBuffer<BoardCourseValue<LocalJet>> d_scene_courses;
    std::vector<int> local_sides;DeviceBuffer<int> d_local_sides;
    std::vector<int> members,row_local,row_local_column,component_groups,component_locals,columns,scatter,csr_offsets,csr_columns;
    std::vector<GroupPlan> groups;std::vector<ComponentPlan> components;std::vector<RowPlan> row_plan;
    std::vector<double> cpu_output,cpu_jac,cpu_white,cpu_stats,cpu_h,cpu_g,cpu_shared;
    std::vector<int> cpu_status;
    DeviceBuffer<double> d_directions,d_weights,d_scales,d_jac,d_white,d_stats,d_h,d_g,d_shared,d_summary;
    DeviceBuffer<int> d_members,d_row_local,d_row_local_column,d_component_groups,d_columns,d_scatter,d_csr_offsets,d_csr_columns;
    DeviceBuffer<GroupPlan> d_groups;DeviceBuffer<ComponentPlan> d_components;DeviceBuffer<RowPlan> d_row_plan;
    cudaEvent_t event[6]{};LinearView host{},device{};
    bool rank2_white_storage=false,unified_rows=false;
    size_t h_count=0,packed_h_count=0,g_count=0,white_count=0,jac_count=0;int max_row_q=0,max_component_q=0;
    bool cpu_ready=false,gpu_ready=false;
    size_t generation=0; // Objective/configuration/layout are immutable on this plan.
    ~Linearization(){for(auto e:event)if(e)cudaEventDestroy(e);}
    static int bounded(size_t n){if(n>size_t(std::numeric_limits<int>::max()))throw std::invalid_argument("sparse index count exceeds int32 identities");return int(n);}
    void prepare(const View& v,int q,const double* dirs,size_t ndirs,const int* ids,size_t nids,
        const double* scale,size_t nlocal,const int* offsets,int ng,const int* rows,size_t nrows,
        const int* ranks,const int* woffsets,const double* w,size_t nw,double delta,cudaStream_t stream,const double* rig_dirs=nullptr,int rig_q=0,const double* rig_lo=nullptr,const double* rig_hi=nullptr,double readout_support=0.,const double* scene_dirs=nullptr,int scene_q=0,const double* scene_lo=nullptr,const double* scene_hi=nullptr,const int* charts=nullptr,int mount_side=0,bool pixels=false,const int* sparse_offsets=nullptr,size_t sparse_offset_count=0,const int* sparse_columns=nullptr,size_t sparse_column_count=0,const std::vector<PriorSpec>& input_priors={}){
        if(q<=0||ng<=0||(!sparse_offsets&&ndirs!=checked_product(v.nc*3,size_t(q)))||nids!=v.n||nrows!=v.n||!ids||!offsets||!rows||!ranks||!woffsets||
           !finite_array(dirs,ndirs)||(nw&&!finite_array(w,nw))||(nlocal&&!finite_array(scale,nlocal))||!finite_scalar(delta)||(!pixels&&delta<=0)||(pixels&&(nw!=0||delta!=0)))
            throw std::invalid_argument("invalid G2 plan shape or finite inputs");
        bounded(v.n);bounded(nlocal);bounded(nw);
        if(offsets[0]!=0||woffsets[0]!=0||offsets[ng]!=int(nrows)||woffsets[ng]!=int(nw))throw std::invalid_argument("G2 group offsets do not cover source rows/W");
        for(size_t k=0;k<nlocal;++k)if(scale[k]<=0)throw std::invalid_argument("station scale must be positive");
        if(sparse_offsets)motion_rows.prepare_sparse(3*v.nc,q,dirs,ndirs,sparse_offsets,sparse_offset_count,sparse_columns,sparse_column_count);
        else{
            directions.assign(dirs,dirs+ndirs);
            const char* oracle=std::getenv("RINKSPACE_DENSE_MOTION_ORACLE");bool dense=oracle&&std::strcmp(oracle,"1")==0;
            motion_rows.prepare(directions,q,!dense);if(!dense)std::vector<double>().swap(directions);
        }
        if(nw)weights.assign(w,w+nw);if(nlocal)scales.assign(scale,scale+nlocal);
        row_local.assign(ids,ids+nids);members.assign(rows,rows+nrows);
        std::vector<int> parent(nlocal),claimed(v.n,0),local_seen(nlocal,-1);std::iota(parent.begin(),parent.end(),0);
        auto root=[&](int i){while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
        auto board_station=[&](int code){
            return v.paths&&code>=0&&size_t(code)<v.npaths&&v.paths[7*code]==7&&
                   (!v.scene_paths||v.scene_paths[code].type==0);
        };
        for(size_t row=0;row<v.n;++row){int local=ids[row];
            if(v.profile_enabled&&v.profile_ids&&v.profile_ids[row]>=0&&local>=0)throw std::invalid_argument("query station is an implicit intersection, not a free local unknown");
            if(local< -1||local>=int(nlocal))throw std::invalid_argument("station identity out of range");
            if(local>=0){
                int old=local_seen[local];
                if(old>=0){
                    bool same_chart=v.codes[old]==v.codes[row]||
                        (v.shared_board_stations&&board_station(v.codes[old])&&board_station(v.codes[row]));
                    if(!same_chart||v.stations[old]!=v.stations[row])
                        throw std::invalid_argument("shared material station has conflicting entity/value");
                }
                local_seen[local]=int(row);
            }
        }
        for(int seen:local_seen)if(seen<0)throw std::invalid_argument("unreferenced local variable");
        groups.reserve(ng);
        for(int gi=0;gi<ng;++gi){int begin=offsets[gi],end=offsets[gi+1],rank=ranks[gi];
            if(begin<0||end<=begin||end>int(nrows)||rank<0||woffsets[gi]<0||woffsets[gi+1]<woffsets[gi]||size_t(woffsets[gi+1])>nw||
               (pixels?(end!=begin+1||rank!=2||woffsets[gi]!=0):size_t(woffsets[gi+1]-woffsets[gi])!=size_t(rank)*2*(end-begin)))throw std::invalid_argument("malformed observation residual group");
            int first=-1;for(int j=begin;j<end;++j){int row=rows[j];if(row<0||row>=int(v.n)||claimed[row]++)throw std::invalid_argument("correlation rows overlap/outside problem");
                if(ids[row]>=0){int r=root(ids[row]);if(first<0)first=r;else parent[r]=root(first);}}
            groups.push_back({begin,end-begin,rank,woffsets[gi],-1,0});}
        for(int count:claimed)if(count!=1)throw std::invalid_argument("correlation partition drops source rows");
        // Reuse identical support patterns; million-row input never duplicates
        // the camera column map or CSR scatter table for every observation.
        std::map<std::vector<int>,int> pattern_ids;std::vector<ColumnPattern> patterns;
        auto intern=[&](std::vector<int>& cols){std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());
            auto it=pattern_ids.find(cols);if(it!=pattern_ids.end())return it->second;
            int id=bounded(patterns.size());patterns.push_back({bounded(columns.size()),bounded(cols.size()),0});columns.insert(columns.end(),cols.begin(),cols.end());pattern_ids.emplace(cols,id);return id;};
        std::vector<std::vector<int>> rig_columns(v.nrig);
        if(rig_dirs){
            if(rig_q!=q)throw std::invalid_argument("joint camera/trajectory column count mismatch");
            rig_directions.assign(rig_dirs,rig_dirs+v.nrig*size_t(v.nr==43?31:27)*q);rig_tangents.resize(v.nrig*size_t(38)*q);
            rig_lower.assign(rig_lo,rig_lo+v.nr*v.nrig);rig_upper.assign(rig_hi,rig_hi+v.nr*v.nrig);
            for(size_t camera=0;camera<v.nrig;++camera)for(int j=0;j<q;++j){bool active=false;for(int k=0;k<(v.nr==43?31:27);++k)active|=rig_dirs[(camera*(v.nr==43?31:27)+size_t(k))*q+j]!=0.;if(active)rig_columns[camera].push_back(j);}
        }
        std::vector<std::vector<int>> scene_columns(v.npaths),parameter_columns(v.nscene);
        if(scene_dirs){
            if(scene_q!=q||!v.scene_paths)throw std::invalid_argument("joint scene/trajectory column count mismatch");
            scene_directions.assign(scene_dirs,scene_dirs+v.nscene*size_t(q));scene_lower.assign(scene_lo,scene_lo+v.nscene);scene_upper.assign(scene_hi,scene_hi+v.nscene);
            scene_chart.assign(v.nscene,0);if(charts)std::copy_n(charts,v.nscene,scene_chart.data());scene_effective.resize(v.nscene*size_t(q));
            for(int j=0;j<q;++j)scene_chart_direction(v.scene_values,v.nscene,scene_chart.data(),scene_dirs,q,j,scene_effective.data());
            scene_active.assign(q,0);
            for(size_t k=0;k<v.nscene;++k)for(int j=0;j<q;++j){
                const int type=scene_chart[k];bool active=false;
                if(type>=3&&type<=5){size_t start=k-size_t(type-3);for(int a=0;a<3;++a)active|=scene_dirs[(start+a)*q+j]!=0.;}
                else if(type==ice_chart_actual_x)active=scene_dirs[k*q+j]!=0.||scene_dirs[9*size_t(q)+j]!=0.;
                else if(type==ice_chart_witness_x||type==ice_chart_witness_radius)active=false;
                else active=scene_dirs[k*q+j]!=0.;
                if(active){parameter_columns[k].push_back(j);scene_active[j]=1;}
            }
            if(v.options&64u){ice_relation_offsets.push_back(0);
                for(int id=0;id<ice_tolerance_margin_count;++id){std::vector<int> cols;
                    ice_relation_source_support(id,[&](int source){cols.insert(cols.end(),parameter_columns[source].begin(),parameter_columns[source].end());},v.nl);
                    std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());
                    ice_relation_columns.insert(ice_relation_columns.end(),cols.begin(),cols.end());ice_relation_offsets.push_back(bounded(ice_relation_columns.size()));}}
            for(size_t k=0;k<v.npaths;++k){auto path=v.scene_paths[k];auto& cols=scene_columns[k];
                auto include=[&](int begin,int count){for(int a=begin;a<begin+count;++a)cols.insert(cols.end(),parameter_columns[a].begin(),parameter_columns[a].end());};
                int kind=v.paths[7*k];if(path.type||kind==3||kind==7)include(0,6);
                if(path.type==1){
                    if(!(v.options&64u)||
                       !ice_tolerance_layout_support(path.code,[&](int index){include(6+index,1);},v.nl))include(6,int(v.nl));
                }
                if(path.type==2){include(path.size,2);include(path.placement,3);if(path.family)include(path.shape,path.shape_count);}
                std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());
            }
            for(int k=0;k<6;++k){LocalJet b[6];for(int j=0;j<6;++j)b[j]={v.board[j],j==k?1.:0.};scene_courses.emplace_back(BoardShapeValue<LocalJet>{b[0],b[1],b[2],b[3],b[4],b[5]});}
        }
        std::vector<std::vector<int>> control_columns(v.nc);
        if(scene_dirs){primitive_offsets.push_back(0);primitives.resize(v.npaths);
            for(size_t k=0;k<v.npaths;++k){if(v.scene_paths[k].type==1){
                primitive_columns.insert(primitive_columns.end(),scene_columns[k].begin(),scene_columns[k].end());
                primitive_paths.insert(primitive_paths.end(),scene_columns[k].size(),int(k));}
                primitive_offsets.push_back(bounded(primitive_columns.size()));}
            primitive_directions.resize(primitive_columns.size());}
        for(size_t c=0;c<v.nc;++c){auto& cols=control_columns[c];
            for(int channel=0;channel<3;++channel){size_t row=3*c+channel;cols.insert(cols.end(),motion_rows.columns.begin()+motion_rows.offsets[row],motion_rows.columns.begin()+motion_rows.offsets[row+1]);}
            std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());}
        std::map<std::tuple<int,int,int,int>,int> support_patterns;row_plan.reserve(v.n);
        MotionSpline spline{v.controls,v.nc,v.first,v.dt};
        for(size_t row=0;row<v.n;++row){int lo=0,hi=0;double basis[4];
            // Exactly the projection's declared time domain. In particular an
            // off-image root must not silently lose a crossed knot's columns.
            double begin=v.first+v.dt,end=v.first+(v.nc-2)*v.dt;
            if(v.projection_time_half>=0.){begin=std::max(begin,v.times[row]-v.projection_time_half);end=std::min(end,v.times[row]+v.projection_time_half);}
            const double actual_half=std::abs(row_camera_view(v,row).rig[37])/2;
            bool valid=finite_scalar(v.times[row])&&v.times[row]-actual_half>=begin-1e-12&&v.times[row]+actual_half<=end+1e-12&&
                spline.basis(begin,lo,basis)==Status::ok&&spline.basis(end,hi,basis)==Status::ok;
            // Invalid source times stay in the problem and fail linearization.
            auto key=std::make_tuple(valid?lo-1:-1,valid?hi+2:-1,scene_dirs?v.codes[row]:-1,int(row_camera(v,row)));auto found=support_patterns.find(key);int id;
            if(found==support_patterns.end()){std::vector<int> cols=rig_columns[row_camera(v,row)];if(scene_dirs)cols.insert(cols.end(),scene_columns[v.codes[row]].begin(),scene_columns[v.codes[row]].end());if(valid)for(int c=std::get<0>(key);c<=std::get<1>(key);++c)cols.insert(cols.end(),control_columns[c].begin(),control_columns[c].end());id=intern(cols);support_patterns.emplace(key,id);}else id=found->second;
            auto pat=patterns[id];row_plan.push_back({pat.begin,pat.count,jac_count});jac_count+=2*size_t(pat.count+1);max_row_q=std::max(max_row_q,pat.count);}
        std::vector<int> by_root(nlocal,-1);std::vector<std::vector<int>> locals,group_ids;
        for(size_t local=0;local<nlocal;++local){int r=root(int(local));if(by_root[r]<0){by_root[r]=bounded(locals.size());locals.emplace_back();group_ids.emplace_back();}locals[by_root[r]].push_back(int(local));}
        row_local_column.assign(v.n,-1);
        for(int gi=0;gi<ng;++gi){auto& g=groups[gi];int ci=-1;for(int j=0;j<g.count;++j){int local=ids[members[g.begin+j]];if(local>=0){ci=by_root[root(local)];break;}}
            // Unrelated fixed groups do not form one artificial global component.
            if(ci<0){ci=bounded(locals.size());locals.emplace_back();group_ids.emplace_back();}g.component=ci;group_ids[ci].push_back(gi);}
        std::vector<int> local_column(nlocal,-1),component_patterns;components.reserve(locals.size());
        for(size_t ci=0;ci<locals.size();++ci){const auto& ll=locals[ci];const auto& gg=group_ids[ci];std::vector<int> cols;
            for(int gi:gg){auto g=groups[gi];for(int j=0;j<g.count;++j){auto rp=row_plan[members[g.begin+j]];cols.insert(cols.end(),columns.begin()+rp.begin,columns.begin()+rp.begin+rp.count);}}
            int id=intern(cols);auto pat=patterns[id];int dim=bounded(size_t(pat.count)+ll.size());component_patterns.push_back(id);
            components.push_back({bounded(component_locals.size()),bounded(ll.size()),bounded(component_groups.size()),bounded(gg.size()),dim,h_count,g_count,pat.begin,pat.count,0,packed_h_count});
            auto& component=components.back();
            if(gg.size()==1&&groups[gg[0]].count==1&&groups[gg[0]].rank==2)component.normal_rank=2;
            h_count+=checked_product(size_t(dim),size_t(dim));
            packed_h_count+=component.normal_rank==2?2*size_t(dim):checked_product(size_t(dim),size_t(dim)+1)/2;
            g_count+=dim;max_component_q=std::max(max_component_q,pat.count);
            for(size_t j=0;j<ll.size();++j)local_column[ll[j]]=int(j);
            component_locals.insert(component_locals.end(),ll.begin(),ll.end());component_groups.insert(component_groups.end(),gg.begin(),gg.end());}
        for(size_t row=0;row<v.n;++row)if(ids[row]>=0)row_local_column[row]=local_column[ids[row]];
        for(auto& g:groups){g.white=white_count;white_count+=checked_product(size_t(g.rank),size_t(components[g.component].dim+1));}
        // Independent raw-pixel components already own both exact Jacobian
        // rows in white. Read that immutable linearization directly instead
        // of keeping a second multi-GB rank-two copy. Mixed/shared/correlated
        // components retain their existing packed normal storage.
        rank2_white_storage=pixels&&!components.empty()&&std::all_of(components.begin(),components.end(),[](const auto& c){return c.normal_rank==2;});
        if(rank2_white_storage)for(auto& c:components){
            const auto& g=groups[component_groups[c.group_begin]];c.packed_h=g.white+1;c.normal_stride=c.dim+1;
        }
        unified_rows=rank2_white_storage;
        if(const char* oracle=std::getenv("RINKSPACE_UNIFIED_PIXEL_JAC"))if(!std::strcmp(oracle,"0"))unified_rows=false;
        if(unified_rows)for(const auto& c:components){const auto g=groups[component_groups[c.group_begin]];auto& rp=row_plan[members[g.begin]];
            rp.jac=g.white+1;rp.stride=c.dim+1;rp.stored=c.dim;}
        priors=input_priors;prior_jac_count=0;
        for(auto& pr:priors){
            std::vector<int> cols;
            for(int t=0;t<8;++t){
                const int idx=pr.indices[t];if(idx<0||pr.coeffs[t]==0.)continue;
                if(pr.kind==0)cols.insert(cols.end(),motion_rows.columns.begin()+motion_rows.offsets[idx],motion_rows.columns.begin()+motion_rows.offsets[idx+1]);
                else if(pr.kind==1&&rig_dirs){
                    const size_t camera=size_t(idx)/v.nr,slot=size_t(idx)%v.nr,chart_rows=v.nr==43?31:27;
                    auto add_chart_row=[&](size_t r){for(int j=0;j<q;++j)if(rig_dirs[(camera*chart_rows+r)*size_t(q)+j]!=0.)cols.push_back(j);};
                    if(slot<15){for(size_t r=0;r<6;++r)add_chart_row(r);}
                    else if(slot>=15&&slot<24)add_chart_row(slot-9);
                    else if(slot>=26&&slot<38)add_chart_row(slot-11);
                    else if(slot>=39&&v.nr==43)add_chart_row(27+slot-39);
                }else if(pr.kind==2&&scene_dirs){
                    cols.insert(cols.end(),parameter_columns[idx].begin(),parameter_columns[idx].end());
                }
            }
            std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());
            pr.col_begin=bounded(prior_columns.size());pr.col_count=bounded(cols.size());
            pr.jac_offset=prior_jac_count;prior_jac_count+=cols.size();
            prior_columns.insert(prior_columns.end(),cols.begin(),cols.end());
        }
        std::vector<std::vector<int>> adjacency(q);for(int i=0;i<q;++i)adjacency[i].push_back(i);
        for(const auto& pat:patterns)for(int i=0;i<pat.count;++i){auto& a=adjacency[columns[pat.begin+i]];a.insert(a.end(),columns.begin()+pat.begin+i,columns.begin()+pat.begin+pat.count);}
        for(const auto& pr:priors)for(int i=0;i<pr.col_count;++i){auto& a=adjacency[prior_columns[pr.col_begin+i]];a.insert(a.end(),prior_columns.begin()+pr.col_begin+i,prior_columns.begin()+pr.col_begin+pr.col_count);}
        csr_offsets.push_back(0);for(auto& a:adjacency){std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());csr_columns.insert(csr_columns.end(),a.begin(),a.end());csr_offsets.push_back(bounded(csr_columns.size()));}
        for(auto& pat:patterns){pat.scatter=scatter.size();for(int i=0;i<pat.count;++i){int global=columns[pat.begin+i];auto first=csr_columns.begin()+csr_offsets[global],last=csr_columns.begin()+csr_offsets[global+1];
            for(int j=i;j<pat.count;++j)scatter.push_back(int(std::lower_bound(first,last,columns[pat.begin+j])-csr_columns.begin()));}}
        for(auto& pr:priors){pr.scatter_offset=prior_scatter.size();for(int i=0;i<pr.col_count;++i){int global=prior_columns[pr.col_begin+i];auto first=csr_columns.begin()+csr_offsets[global],last=csr_columns.begin()+csr_offsets[global+1];
            for(int j=i;j<pr.col_count;++j)prior_scatter.push_back(int(std::lower_bound(first,last,prior_columns[pr.col_begin+j])-csr_columns.begin()));}}
        for(size_t ci=0;ci<components.size();++ci)components[ci].scatter=patterns[component_patterns[ci]].scatter;
        if(rank2_white_storage&&std::all_of(components.begin(),components.end(),[](const auto& c){return c.local_count<=1;})){
            std::vector<std::vector<int>> buckets(patterns.size());
            for(size_t ci=0;ci<components.size();++ci)buckets[component_patterns[ci]].push_back(int(ci));
            for(size_t id=0;id<buckets.size();++id){const auto& bucket=buckets[id];const auto p=patterns[id];
                for(size_t begin=0;begin<bucket.size();begin+=32){int count=int(std::min(size_t(32),bucket.size()-begin));
                    tiles.push_back({bounded(tile_components.size()),count,p.begin,p.count,p.scatter});
                    tile_components.insert(tile_components.end(),bucket.begin()+begin,bucket.begin()+begin+count);}}}
        rig_rows.prepare(rig_directions,q);scene_rows.prepare(scene_directions,q);
        size_t planned=motion_rows.bytes()+rig_rows.bytes()+scene_rows.bytes()+8*(directions.size()+weights.size()+scales.size()+(unified_rows?0:jac_count)+white_count+3*size_t(ng)+(rank2_white_storage?0:packed_h_count)+g_count+csr_columns.size()+q+4)+
            4*(nlocal+members.size()+row_local.size()+row_local_column.size()+component_groups.size()+columns.size()+scatter.size()+csr_offsets.size()+csr_columns.size())+
            sizeof(GroupPlan)*groups.size()+sizeof(ComponentPlan)*components.size()+sizeof(RowPlan)*row_plan.size();
        planned+=8*(2*scene_directions.size()+scene_lower.size()+scene_upper.size()+rig_directions.size()+rig_tangents.size()+rig_lower.size()+rig_upper.size())+4*(scene_chart.size()+scene_active.size()+ice_relation_offsets.size()+ice_relation_columns.size())+sizeof(BoardCourseValue<LocalJet>)*scene_courses.size();
        planned+=sizeof(ScenePrimitive<double>)*primitives.size()+sizeof(ScenePrimitive<LocalJet>)*primitive_directions.size()+sizeof(int)*(primitive_offsets.size()+primitive_columns.size()+primitive_paths.size());
        planned+=sizeof(ComponentTile)*tiles.size()+sizeof(int)*tile_components.size();
        planned+=sizeof(PriorSpec)*priors.size()+sizeof(int)*(prior_columns.size()+prior_scatter.size())+sizeof(double)*(prior_jac_count+3*priors.size());
        size_t free,total;cuda_check(cudaMemGetInfo(&free,&total));
        if(planned>free)throw std::runtime_error("sparse linearization needs "+std::to_string(planned)+" device bytes; available "+std::to_string(free)+"; original correlation components retained");
        host={groups.data(),components.data(),row_plan.data(),members.data(),component_groups.data(),row_local.data(),row_local_column.data(),columns.data(),scatter.data(),csr_offsets.data(),csr_columns.data(),directions.empty()?nullptr:directions.data(),scales.data(),weights.data(),q,ng,bounded(components.size()),csr_columns.size(),delta};
        d_directions.upload(directions,stream);d_weights.upload(weights,stream);d_scales.upload(scales,stream);
        d_members.upload(members,stream);d_row_local.upload(row_local,stream);d_row_local_column.upload(row_local_column,stream);d_component_groups.upload(component_groups,stream);
        d_columns.upload(columns,stream);d_scatter.upload(scatter,stream);d_csr_offsets.upload(csr_offsets,stream);d_csr_columns.upload(csr_columns,stream);
        d_groups.upload(groups,stream);d_components.upload(components,stream);d_row_plan.upload(row_plan,stream);
        d_jac.allocate(unified_rows?0:jac_count);d_white.allocate(white_count);d_stats.allocate(3*size_t(ng));d_h.allocate(rank2_white_storage?0:packed_h_count);d_g.allocate(g_count);d_shared.allocate(csr_columns.size()+q);d_summary.allocate(4);
        device={d_groups.data,d_components.data,d_row_plan.data,d_members.data,d_component_groups.data,d_row_local.data,d_row_local_column.data,d_columns.data,d_scatter.data,d_csr_offsets.data,d_csr_columns.data,d_directions.data,d_scales.data,d_weights.data,q,ng,bounded(components.size()),csr_columns.size(),delta};
        host.pixel_residuals=device.pixel_residuals=pixels;
        host.unified_rows=device.unified_rows=unified_rows;
        if(const char* chain=std::getenv("RINKSPACE_SCENE_CHAIN")){
            if(std::strcmp(chain,"0")&&std::strcmp(chain,"1"))throw std::invalid_argument("RINKSPACE_SCENE_CHAIN must be 0 or 1");
            host.scene_chain=device.scene_chain=std::strcmp(chain,"0")!=0;}
        motion_rows.upload(stream);rig_rows.upload(stream);scene_rows.upload(stream);
        host.motion_rows=motion_rows.host();host.rig_rows=rig_rows.host();host.scene_rows=scene_rows.host();
        device.motion_rows=motion_rows.device();device.rig_rows=rig_rows.device();device.scene_rows=scene_rows.device();
        if(rig_dirs){
            d_rig_directions.upload(rig_directions,stream);d_rig_tangents.allocate(rig_tangents.size());d_rig_lower.upload(rig_lower,stream);d_rig_upper.upload(rig_upper,stream);
            host.rig_directions=rig_directions.data();host.rig_tangents=rig_tangents.data();host.rig_lower=rig_lower.data();host.rig_upper=rig_upper.data();host.max_readout=readout_support;
            device.rig_directions=d_rig_directions.data;device.rig_tangents=d_rig_tangents.data;device.rig_lower=d_rig_lower.data;device.rig_upper=d_rig_upper.data;device.max_readout=readout_support;
        }
        if(scene_dirs){
            d_scene_chart.upload(scene_chart,stream);d_scene_effective.upload(scene_effective,stream);
            d_scene_active.upload(scene_active,stream);host.scene_active=scene_active.data();device.scene_active=d_scene_active.data;
            d_ice_relation_offsets.upload(ice_relation_offsets,stream);d_ice_relation_columns.upload(ice_relation_columns,stream);
            host.ice_relation_offsets=ice_relation_offsets.empty()?nullptr:ice_relation_offsets.data();host.ice_relation_columns=ice_relation_columns.data();
            device.ice_relation_offsets=d_ice_relation_offsets.data;device.ice_relation_columns=d_ice_relation_columns.data;
            d_scene_directions.upload(scene_directions,stream);d_scene_lower.upload(scene_lower,stream);d_scene_upper.upload(scene_upper,stream);d_scene_courses.upload(scene_courses,stream);
            host.scene_steps=scene_directions.data();host.scene_chart=scene_chart.data();host.scene_directions=scene_effective.data();host.scene_lower=scene_lower.data();host.scene_upper=scene_upper.data();host.scene_courses=scene_courses.data();
            device.scene_steps=d_scene_directions.data;device.scene_chart=d_scene_chart.data;device.scene_directions=d_scene_effective.data;device.scene_lower=d_scene_lower.data;device.scene_upper=d_scene_upper.data;device.scene_courses=d_scene_courses.data;
        }
        local_sides.assign(nlocal,0);d_local_sides.upload(local_sides,stream);host.local_sides=local_sides.data();device.local_sides=d_local_sides.data;
        host.mount_side=device.mount_side=mount_side;
        if(!tiles.empty()){d_tiles.upload(tiles,stream);d_tile_components.upload(tile_components,stream);
            host.tiles=tiles.data();host.tile_components=tile_components.data();host.ntiles=bounded(tiles.size());
            device.tiles=d_tiles.data;device.tile_components=d_tile_components.data;device.ntiles=bounded(tiles.size());}
        if(!primitive_offsets.empty()){
            d_primitives.allocate(primitives.size());d_primitive_directions.allocate(primitive_directions.size());
            d_primitive_offsets.upload(primitive_offsets,stream);d_primitive_columns.upload(primitive_columns,stream);d_primitive_paths.upload(primitive_paths,stream);
            host.primitive_offsets=primitive_offsets.data();host.primitive_columns=primitive_columns.data();host.primitive_paths=primitive_paths.data();host.primitive_directions=primitive_directions.data();
            device.primitive_offsets=d_primitive_offsets.data;device.primitive_columns=d_primitive_columns.data;device.primitive_paths=d_primitive_paths.data;device.primitive_directions=d_primitive_directions.data;}
        if(!priors.empty()){
            cpu_prior_jac.resize(prior_jac_count);cpu_prior_stats.resize(3*priors.size());
            d_priors.upload(priors,stream);d_prior_columns.upload(prior_columns,stream);d_prior_scatter.upload(prior_scatter,stream);
            d_prior_jac.allocate(prior_jac_count);d_prior_stats.allocate(3*priors.size());
            host.priors=priors.data();host.prior_columns=prior_columns.data();host.prior_scatter=prior_scatter.data();
            host.prior_jac=cpu_prior_jac.data();host.prior_stats=cpu_prior_stats.data();host.npriors=bounded(priors.size());
            device.priors=d_priors.data;device.prior_columns=d_prior_columns.data;device.prior_scatter=d_prior_scatter.data;
            device.prior_jac=d_prior_jac.data;device.prior_stats=d_prior_stats.data;device.npriors=bounded(priors.size());
        }
        for(auto& e:event)cuda_check(cudaEventCreate(&e));
    }
    double* h_values()const{return rank2_white_storage?d_white.data:d_h.data;}
    double* jac_values()const{return unified_rows?d_white.data:d_jac.data;}
    size_t normal_storage_count()const{return rank2_white_storage?white_count:packed_h_count;}
    size_t device_bytes()const{return d_priors.bytes()+d_prior_columns.bytes()+d_prior_scatter.bytes()+d_prior_jac.bytes()+d_prior_stats.bytes()+d_ice_relation_offsets.bytes()+d_ice_relation_columns.bytes()+d_tiles.bytes()+d_tile_components.bytes()+d_primitives.bytes()+d_primitive_directions.bytes()+d_primitive_offsets.bytes()+d_primitive_columns.bytes()+d_primitive_paths.bytes()+motion_rows.bytes()+rig_rows.bytes()+scene_rows.bytes()+d_local_sides.bytes()+d_scene_chart.bytes()+d_scene_effective.bytes()+d_scene_active.bytes()+d_scene_directions.bytes()+d_scene_lower.bytes()+d_scene_upper.bytes()+d_scene_courses.bytes()+d_rig_directions.bytes()+d_rig_tangents.bytes()+d_rig_lower.bytes()+d_rig_upper.bytes()+d_directions.bytes()+d_weights.bytes()+d_scales.bytes()+d_members.bytes()+d_row_local.bytes()+d_row_local_column.bytes()+d_component_groups.bytes()+d_columns.bytes()+d_scatter.bytes()+d_csr_offsets.bytes()+d_csr_columns.bytes()+d_groups.bytes()+d_components.bytes()+d_row_plan.bytes()+d_jac.bytes()+d_white.bytes()+d_stats.bytes()+d_h.bytes()+d_g.bytes()+d_shared.bytes()+d_summary.bytes();}
    void cpu(View v,double* summary){
        const auto& l=host;cpu_output.resize(v.n*11);cpu_status.resize(v.n);cpu_jac.resize(unified_rows?white_count:jac_count);cpu_white.resize(white_count);cpu_stats.resize(3*size_t(l.ng));cpu_h.resize(h_count);cpu_g.resize(g_count);cpu_shared.assign(l.nnz+l.q,0.);
        if(host.scene_directions)for(int q=0;q<host.q;++q)scene_chart_direction(v.scene_values,v.nscene,host.scene_chart,host.scene_steps,host.q,q,scene_effective.data());
        if(host.scene_directions)for(int k=0;k<6;++k){LocalJet b[6];for(int j=0;j<6;++j)b[j]={v.board[j],j==k?1.:0.};scene_courses[k]=BoardCourseValue<LocalJet>({b[0],b[1],b[2],b[3],b[4],b[5]});}
        if(host.rig_directions)for(size_t camera=0;camera<v.nrig;++camera){auto cv=camera_view(v,camera);auto cl=camera_linear_view(host,v.nr,camera);for(int q=0;q<host.q;++q)motion_rig_tangent(cv.rig,cl.rig_directions,host.q,q,cl.rig_tangents);}
        if(!primitives.empty()){for(size_t k=0;k<primitives.size();++k)primitives[k]=scene_primitive_value(v,k);
            for(size_t k=0;k<primitive_directions.size();++k)primitive_directions[k]=scene_primitive_direction(v,host,primitive_paths[k],primitive_columns[k]);v.primitives=primitives.data();}
        for(size_t row=0;row<v.n;++row)linearize_row(v,l,row,cpu_output.data()+11*row,cpu_status.data()+row,cpu_jac.data()+row_plan[row].jac);
        for(int gi=0;gi<l.ng;++gi){auto g=groups[gi];int d=components[g.component].dim;for(int k=0;k<g.rank;++k)for(int col=0;col<d+1;++col)cpu_white[g.white+size_t(k)*(d+1)+col]=whiten_element(l,gi,k,col,cpu_output.data(),cpu_jac.data());group_loss(l,gi,cpu_white.data(),cpu_stats.data()+3*size_t(gi));}
        for(int ci=0;ci<l.ncomponents;++ci)for(int a=0;a<components[ci].local_count;++a)choose_corner_station(v,l,ci,a,cpu_output.data(),cpu_jac.data(),cpu_white.data(),cpu_stats.data());
        for(int gi=0;gi<l.ng;++gi){auto g=groups[gi];int d=components[g.component].dim;for(int k=0;k<g.rank;++k)for(int col=1;col<d+1;++col)cpu_white[g.white+size_t(k)*(d+1)+col]=whiten_element(l,gi,k,col,cpu_output.data(),cpu_jac.data());}
        for(int ci=0;ci<l.ncomponents;++ci){auto c=components[ci];for(int i=0;i<c.dim;++i){for(int j=0;j<c.dim;++j)cpu_h[c.h+size_t(i)*c.dim+j]=block_element(l,ci,i,j,false,cpu_white.data(),cpu_stats.data());cpu_g[c.g+i]=block_element(l,ci,i,0,true,cpu_white.data(),cpu_stats.data());}
            for(int i=0;i<c.q_count;++i){cpu_shared[l.nnz+columns[c.q_begin+i]]+=cpu_g[c.g+i];for(int j=i;j<c.q_count;++j)cpu_shared[scatter[c.scatter+upper_index(c.q_count,i,j)]]+=cpu_h[c.h+size_t(i)*c.dim+j];}}
        for(int m=0;m<l.npriors;++m){
            prior_linearize_one(v,l,m);
            const auto pr=priors[m];const double r=cpu_prior_stats[3*size_t(m)],gamma=cpu_prior_stats[3*size_t(m)+1];
            for(int a=0;a<pr.col_count;++a){
                const double ja=cpu_prior_jac[pr.jac_offset+a];
                cpu_shared[l.nnz+prior_columns[pr.col_begin+a]]+=gamma*ja*r;
                for(int b=a;b<pr.col_count;++b)cpu_shared[prior_scatter[pr.scatter_offset+upper_index(pr.col_count,a,b)]]+=gamma*ja*cpu_prior_jac[pr.jac_offset+b];
            }
        }
        std::fill(summary,summary+4,0.);for(auto st:cpu_status)summary[0]+=st!=0;
        for(int gi=0;gi<l.ng;++gi){summary[1]+=.5*cpu_stats[3*size_t(gi)];summary[2]+=cpu_stats[3*size_t(gi)+2];summary[3]+=cpu_stats[3*size_t(gi)+1]<1.;}
        for(int m=0;m<l.npriors;++m){const double r=cpu_prior_stats[3*size_t(m)],gamma=cpu_prior_stats[3*size_t(m)+1],loss=cpu_prior_stats[3*size_t(m)+2];
            summary[0]+=(!finite_scalar(r)||!finite_scalar(gamma)||!finite_scalar(loss))?1.:0.;
            summary[1]+=.5*r*r;summary[2]+=loss;summary[3]+=gamma<1.;}
        cpu_ready=summary[0]==0&&finite_array(summary,4);
    }
};
