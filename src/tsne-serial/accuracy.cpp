// Independent analytic probabilities, dense convolution, pair-force and update
// oracles. The production routines are each called once per test, never used
// as their own expected-result generator.
#include "engine.h"
#include <iomanip>

static int checks=0;
static double worst=0;
static void check(double actual, double expected, const char* stage) {
    double error=std::abs(actual-expected)/std::max(1.0,std::abs(expected));
    worst=std::max(worst,error); ++checks;
    if (!std::isfinite(actual) || error>1e-3) {
        std::cerr << "FAIL " << stage << " actual=" << actual << " expected=" << expected << " error=" << error << '\n';
        throw std::runtime_error("Independent accuracy failure");
    }
}
int main() {
    try {
        const int n=4, k=4;
        Floats distances(n*k);
        double raw[n*k]={}, sums[n]={};
        for (int i=0; i<n; ++i) {
            double a=0.2+0.1*i, offset=0.02*i;
            for (int j=1; j<k; ++j) {
                distances[i*k+j]=float(offset+a*j);
                raw[i*k+j]=std::exp(-std::log(2.0)/a*(offset+a*j));
                sums[i]+=raw[i*k+j];
            }
        }
        double entropy=0;
        for (double weight : {4.0/7,2.0/7,1.0/7}) entropy-=weight*std::log(weight);
        Floats p=probabilities(distances,n,k,float(std::exp(entropy)),1e-4f);
        for (int i=0; i<n; ++i) for (int j=0; j<k; ++j)
            check(p[i*k+j],raw[i*k+j]/sums[j],"analytic probability / source column normalization");
        std::vector<int> indices={0,1,2,3, 1,0,2,3, 2,0,1,3, 3,0,1,2};
        Floats symmetric=symmetrize(p,indices,n,k);
        double dense[n*n]={};
        for (int i=0; i<n; ++i) for (int r=0; r<k; ++r) dense[i*n+indices[i*k+r]]+=p[i*k+r];
        for (int i=0; i<n; ++i) for (int r=0; r<k; ++r) {
            int j=indices[i*k+r];
            check(symmetric[i*k+r],(dense[i*n+j]+dense[j*n+i])/(2*n),"symmetrization");
        }

        // A small grid makes a direct, untransformed cyclic convolution feasible.
        // Production benchmark always keeps the original 130 boxes per dimension.
        Floats points={-0.03f,0.01f,0.04f,-0.02f, 0.025f,-0.035f,0.015f,0.005f};
        Nbody body(n,2);
        auto bounds=std::minmax_element(points.begin(),points.end());
        double minimum=*bounds.first, maximum=*bounds.second;
        body.evaluate(points,float(minimum),float(maximum));
        int side=body.side, full=body.full;
        double width=(maximum-minimum)/body.boxes;
        double weights[4*6*6]={};
        double lagrange[n][2][3]={};
        int bx[n],by[n];
        for (int i=0; i<n; ++i) {
            double x=points[i],y=points[n+i];
            bx[i]=std::min(body.boxes-1,std::max(0,int((x-minimum)/width)));
            by[i]=std::min(body.boxes-1,std::max(0,int((y-minimum)/width)));
            for (int axis=0; axis<2; ++axis) {
                double t=((axis==0?x:y)-minimum-(axis==0?bx[i]:by[i])*width)/width;
                for (int a=0; a<3; ++a) {
                    double value=1;
                    for (int b=0; b<3; ++b) if (a!=b)
                        value *= (t-(b+0.5)/3.0)/((a-b)/3.0);
                    lagrange[i][axis][a]=value;
                }
            }
            double charge[4]={1,x,y,x*x+y*y};
            for (int a=0; a<3; ++a) for (int b=0; b<3; ++b) for (int term=0; term<4; ++term)
                weights[4*((bx[i]*3+a)*side+by[i]*3+b)+term] += lagrange[i][0][a]*lagrange[i][1][b]*charge[term];
        }
        for (int pos=0; pos<4*side*side; ++pos) check(body.weights[pos],weights[pos],"Lagrange charge scatter");
        double nodes[4*6*6]={};
        for (int x=0; x<side; ++x) for (int y=0; y<side; ++y)
            for (int a=0; a<side; ++a) for (int b=0; b<side; ++b) {
                int dx=(x+side-a+full)%full, dy=(y+side-b+full)%full;
                // Source generating matrix leaves row and column zero unfilled.
                double kernel=0;
                if (dx!=0 && dy!=0) {
                    double rx=(dx-side)*width/3, ry=(dy-side)*width/3;
                    kernel=1/std::pow(1+rx*rx+ry*ry,2);
                }
                for (int term=0; term<4; ++term)
                    nodes[4*(x*side+y)+term]+=weights[4*(a*side+b)+term]*kernel;
            }
        for (int pos=0; pos<4*side*side; ++pos) check(body.nodes[pos],nodes[pos],"DFT versus direct convolution");
        double potential[4*n]={};
        for (int i=0; i<n; ++i) for (int a=0; a<3; ++a) for (int b=0; b<3; ++b)
            for (int term=0; term<4; ++term)
                potential[4*i+term]+=lagrange[i][0][a]*lagrange[i][1][b]*nodes[4*((bx[i]*3+a)*side+by[i]*3+b)+term];
        for (int i=0; i<4*n; ++i) check(body.potentials[i],potential[i],"potential gather");
        Floats rep(2*n),attr(2*n);
        float normalization=repulsion(rep,points,body.potentials,n);
        double norm=0;
        for (int i=0; i<n; ++i) {
            double x=points[i],y=points[n+i];
            norm+=(1+x*x+y*y)*potential[4*i]-2*(x*potential[4*i+1]+y*potential[4*i+2])+potential[4*i+3]-1;
            check(rep[i],x*potential[4*i]-potential[4*i+1],"repulsive x");
            check(rep[n+i],y*potential[4*i]-potential[4*i+2],"repulsive y");
        }
        check(normalization,norm,"normalization minus self terms");
        attraction(attr,points,symmetric,indices,n,k);
        for (int i=0; i<n; ++i) {
            double fx=0,fy=0;
            for (int j=0; j<n; ++j) {
                double dx=double(points[i])-points[j],dy=double(points[n+i])-points[n+j];
                double q=1/(1+dx*dx+dy*dy);
                double probability=(dense[i*n+j]+dense[j*n+i])/(2*n);
                fx+=probability*q*dx; fy+=probability*q*dy;
            }
            check(attr[i],fx,"dense attractive x"); check(attr[n+i],fy,"dense attractive y");
        }
        Floats gains(2*n),velocity(2*n);
        double expected_points[2*n],expected_velocity[2*n],expected_gains[2*n],norm2=0;
        for (int i=0; i<2*n; ++i) {
            gains[i]=i==0 ? 0.001f : 1.0f;
            velocity[i]=(i%2==0 ? -0.01f : 0.02f);
            double gradient=12*double(attr[i])-double(rep[i])/normalization;
            double gain=std::signbit(gradient)!=std::signbit(velocity[i]) ? double(gains[i])+0.2 : double(gains[i])*0.8;
            expected_gains[i]=std::max(0.01,gain);
            expected_velocity[i]=0.5*velocity[i]-200*expected_gains[i]*gradient;
            expected_points[i]=points[i]+expected_velocity[i]; norm2+=expected_velocity[i]*expected_velocity[i];
        }
        float gradient_norm=integrate(points,attr,rep,gains,velocity,200,normalization,0.5f,12);
        for (int i=0; i<2*n; ++i) {
            check(points[i],expected_points[i],"integration"); check(velocity[i],expected_velocity[i],"momentum velocity");
            check(gains[i],expected_gains[i],"adaptive gains and floor"); check(attr[i],0,"attraction reset"); check(rep[i],0,"repulsion reset");
        }
        check(gradient_norm,std::sqrt(norm2),"gradient norm");
        std::cout << "PASS independent source/math accuracy: " << checks << " checks, max scaled error " << std::setprecision(9) << worst << " (tolerance 0.001)\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
