#ifndef ISING_H
#define ISING_H

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include"processing.h"
#include"randutils.hpp"

// static uint64_t seed = 328575958951598690;
// randutils::seed_seq_fe128 seeder{uint32_t(seed),uint32_t(seed >> 32)};
// std::mt19937 mt19937Engine(seeder);
// std::uniform_real_distribution<> rDist(0.0, 1.0);

class isingLattice{
    private:
        const int N, L, L2;
        int *lattice; // lattice
        int *nn, *nnn; // neighbours
        std::vector<int> freeSites;
        std::uniform_int_distribution<> lDist, indexDist;
        std::uniform_real_distribution<> rDist;
        std::mt19937 *mt19937Engine;
        void genNeighbours(void){
            for (int i = 0; i < N; ++i)
            {
                nn[6*i+0] = (mod(i,L)==0) ?  i+L-1 : i-1;
                nn[6*i+1] = (mod(i+1,L)==0) ? i+1-L : i+1;
                nn[6*i+2] = (mod(i,L2)<L)?(i-mod(i,L2))+L2-(L-mod(i,L)):i-L;
                nn[6*i+3] = (mod(i,L2)>=L2-L)?(i-mod(i,L2))+mod(i,L):i+L;
                nn[6*i+4] = mod(i-L2,N);
                nn[6*i+5] = mod(i+L2,N);
            }
            for (int i = 0; i < N; i++)
            {
                nnn[12*i+0] = nn[6*nn[6*i+0]+2];
                nnn[12*i+1] = nn[6*nn[6*i+1]+2];
                nnn[12*i+2] = nn[6*nn[6*i+0]+3];
                nnn[12*i+3] = nn[6*nn[6*i+1]+3];
                nnn[12*i+4] = nn[6*nn[6*i+0]+4];
                nnn[12*i+5] = nn[6*nn[6*i+1]+4];
                nnn[12*i+6] = nn[6*nn[6*i+0]+5];
                nnn[12*i+7] = nn[6*nn[6*i+1]+5];
                nnn[12*i+8] = nn[6*nn[6*i+3]+5];
                nnn[12*i+9] = nn[6*nn[6*i+2]+5];
                nnn[12*i+10] = nn[6*nn[6*i+2]+4];
                nnn[12*i+11] = nn[6*nn[6*i+3]+4];
            }
        };
    public:
        isingLattice(int l, std::mt19937 *rng): N(l*l*l), L(l), L2(l*l), mt19937Engine(rng){
            lDist = std::uniform_int_distribution<>(0, N-1);
            indexDist = std::uniform_int_distribution<>(0, L-1);
            rDist = std::uniform_real_distribution<>(0.0, 1.0);
            lattice = new int[N];
            nn = new int[6*N];
            nnn = new int[12*N];
            genNeighbours();
        };

        void initialise(double m0){
            // for(int i=0; i<N; ++i)
            //     lattice[i] = (rDist(*mt19937Engine) < m0)? 1 : -1;
            for(int i=0; i<N; ++i)
                lattice[i] = (rDist(*mt19937Engine) < (1.0+m0)/2.0)? 1 : -1;

            freeSites.clear();
            for (int idx = 0; idx < N; ++idx){
                freeSites.push_back(idx);
            // std::random_shuffle(freeSites.begin(), freeSites.end());
            }
        }

        int spin(int x, int y, int z) const{
            int index = (x*L2 + y*L + z) % N;
            return lattice[index];
        }

        void fixPlanesOfSites(int, int, int);
        void metropolis3DimSweep(double, double);
        void metro3DIsingSweep(double);
        void metropolis3DimSweeps(double, double, int);
        void metro3DIsingTyp(double);
        void metropolis3DimSweepTyp(double, double);
        void metropolis3DimStep(double, double, int);
        void metropolis3DimZeroTempSweep(double);
        double magnetisation(void) const;
        void magFukiNukeX(double &abs, double &sqr) const;
        void magFukiNukeY(double &abs, double &sqr) const;
        void magFukiNukeZ(double &abs, double &sqr) const;
        double energy3D(double) const;
        double siteEnergy3D(int, double) const;
        double siteEnergyAlt(int) const;
        void writeConfig(std::ostream &data) const;
        void printConfig(std::ostream &data) const;
        void flipSeriesOfSites(int, int);
        void flipPlanes(int);
        void flipPlanes();
        ~isingLattice() {
            delete[] lattice;
            delete[] nn;
            delete[] nnn;
        };
};


void isingLattice::fixPlanesOfSites(int i, int j, int k){
    std::vector<int> fixedSites;
    for (int x = 0; x < L; ++x){
        for (int y = 0; y < L; ++y){
            lattice[i*L2 + x*L + y] = 1;
            lattice[x*L2 + j*L + y] = 1;
            lattice[x*L2 + y*L + k] = 1;
            fixedSites.push_back(i*L2 + x*L + y);
            fixedSites.push_back(x*L2 + j*L + y);
            fixedSites.push_back(x*L2 + y*L + k);
        }
    }
    freeSites.clear();
    for (int idx = 0; idx < N; ++idx){
        if (std::find(fixedSites.begin(), fixedSites.end(), idx) == fixedSites.end()){
            freeSites.push_back(idx);
        }
    }
    lDist = std::uniform_int_distribution<>(0, freeSites.size()-1);
}

void isingLattice::writeConfig(std::ostream &data) const{
    for(int i=0; i<N; ++i){
        switch (lattice[i]){
            case 1:
                data.write("1", 1);
                break;
            case -1:
                data.write("0", 1);
                break;
            default:
                std::cerr << "Error: lattice value not 1 or -1" << std::endl;
                exit(0);
        }
    }
    data.write("\n", 1);
}

void isingLattice::printConfig(std::ostream &data) const{
    for(int i=0; i<L; ++i){
        for(int j=0; j<L; ++j){
            for(int k=0; k<L; ++k){
                switch (lattice[i*L2 + j*L + k]){
                    case 1:
                        data.write("1", 1);
                        break;
                    case -1:
                        data.write("0", 1);
                        break;
                    default:
                        std::cerr << "Error: lattice value not 1 or -1" << std::endl;
                        exit(0);
                }
            }
            data.write(" ", 1);
        }
        data.write("\n", 1);
    }
    data.write("\n", 1);
}

// double isingLattice::energy3D(double k=0.0) const{
//     double e = 0.0;
//     for(int x=0; x< N; ++x)
//         e += siteEnergy3D(x,k);
//     return e/((double) 4 * N);
// }
double isingLattice::energy3D(double k=0.0) const{
    double e = 0.0;
    for(int x=0; x<N; ++x){
        double pair = -2.0*k*(lattice[nn[6*x+0]] + lattice[nn[6*x+1]]
                            + lattice[nn[6*x+2]] + lattice[nn[6*x+3]]
                            + lattice[nn[6*x+4]] + lattice[nn[6*x+5]]);
        pair += k/2.0*(lattice[nnn[12*x+0]]  + lattice[nnn[12*x+1]]
                     + lattice[nnn[12*x+2]]  + lattice[nnn[12*x+3]]
                     + lattice[nnn[12*x+4]]  + lattice[nnn[12*x+5]]
                     + lattice[nnn[12*x+6]]  + lattice[nnn[12*x+7]]
                     + lattice[nnn[12*x+8]]  + lattice[nnn[12*x+9]]
                     + lattice[nnn[12*x+10]] + lattice[nnn[12*x+11]]);
        e += siteEnergy3D(x,k) + pair*lattice[x];
    }
    return e/((double)4*N);
}

double isingLattice::magnetisation(void) const{
    double m=0.0;
    for (int i = 0; i < N; ++i) m += lattice[i];
    return m/N;
}

void isingLattice::magFukiNukeX(double &abs, double &sqr) const{
    abs = 0.0; sqr = 0.0;
    for (int x = 0; x < L; ++x){
        double tmp = 0.0;
        for (int y = 0; y < L; ++y)
            for (int z = 0; z < L; ++z)
                tmp += spin(x, y, z) * spin(x+1, y, z);
        abs += std::abs(tmp);
        sqr += tmp * tmp;
    }
    abs = abs/(L*L*L); sqr = sqr/(L*L*L*L*L);
}

void isingLattice::magFukiNukeY(double &abs, double &sqr) const{
    abs = 0.0; sqr = 0.0;
    for (int y = 0; y < L; ++y){
        double tmp = 0.0;
        for (int z = 0; z < L; ++z)
            for (int x = 0; x < L; ++x)
                tmp += spin(x, y, z) * spin(x, y+1, z);
        abs += std::abs(tmp);
        sqr += tmp * tmp;
    }
    abs = abs/(L*L*L); sqr = sqr/(L*L*L*L*L);
}

void isingLattice::magFukiNukeZ(double &abs, double &sqr) const{
    abs = 0.0; sqr = 0.0;
    for (int z = 0; z < L; ++z){
        double tmp = 0.0;
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                tmp += spin(x, y, z) * spin(x, y, z+1);

        abs += std::abs(tmp);
        sqr += tmp * tmp;
    }
    abs = abs/(L*L*L); sqr = sqr/(L*L*L*L*L);
}

double isingLattice::siteEnergy3D(int x, double k) const{
    double energy;
    energy = -2.0*k*(lattice[nn[6*x+0]] +lattice[nn[6*x+1]] +lattice[nn[6*x+2]] 
                    + lattice[nn[6*x+3]] +lattice[nn[6*x+4]] +lattice[nn[6*x+5]]);
    energy += k/2.0*(lattice[nnn[12*x+0]] + lattice[nnn[12*x+1]]
                    + lattice[nnn[12*x+2]] + lattice[nnn[12*x+3]]
                    + lattice[nnn[12*x+4]] + lattice[nnn[12*x+5]]
                    + lattice[nnn[12*x+6]] + lattice[nnn[12*x+7]]
                    + lattice[nnn[12*x+8]] + lattice[nnn[12*x+9]]
                    + lattice[nnn[12*x+10]] + lattice[nnn[12*x+11]]);
    energy += -(1.0-k)/2.0*(lattice[nn[6*x+0]]*lattice[nn[6*x+2]]*lattice[nnn[12*x+0]]
                        + lattice[nn[6*x+1]]*lattice[nn[6*x+2]]*lattice[nnn[12*x+1]]
                        + lattice[nn[6*x+0]]*lattice[nn[6*x+3]]*lattice[nnn[12*x+2]]
                        + lattice[nn[6*x+1]]*lattice[nn[6*x+3]]*lattice[nnn[12*x+3]]
                        + lattice[nn[6*x+0]]*lattice[nn[6*x+4]]*lattice[nnn[12*x+4]]
                        + lattice[nn[6*x+1]]*lattice[nn[6*x+4]]*lattice[nnn[12*x+5]]
                        + lattice[nn[6*x+0]]*lattice[nn[6*x+5]]*lattice[nnn[12*x+6]]
                        + lattice[nn[6*x+1]]*lattice[nn[6*x+5]]*lattice[nnn[12*x+7]]
                        + lattice[nn[6*x+4]]*lattice[nn[6*x+3]]*lattice[nnn[12*x+11]]
                        + lattice[nn[6*x+2]]*lattice[nn[6*x+4]]*lattice[nnn[12*x+10]]
                        + lattice[nn[6*x+3]]*lattice[nn[6*x+5]]*lattice[nnn[12*x+8]]
                        + lattice[nn[6*x+2]]*lattice[nn[6*x+5]]*lattice[nnn[12*x+9]]);
    return energy*lattice[x];
}

double isingLattice::siteEnergyAlt(int x) const{
    double energy;
    energy = lattice[nn[6*x+0]] +lattice[nn[6*x+1]] +lattice[nn[6*x+2]] 
            +lattice[nn[6*x+3]] +lattice[nn[6*x+4]] +lattice[nn[6*x+5]];
    return energy*lattice[x];
}

void isingLattice::metro3DIsingSweep(double beta){
    double ide;
    for(int i=0; i<N; ++i){
        int x = lDist(*mt19937Engine);
        ide = siteEnergyAlt(x);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}
void isingLattice::metro3DIsingTyp(double beta){
    double ide;
    for(auto &x : freeSites){
        ide = siteEnergyAlt(x);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}

void isingLattice::metropolis3DimSweep(double beta, double k=0.0){
    double ide;
    for(int i=0; i<N; ++i){
        int x = freeSites[lDist(*mt19937Engine)];
        ide = -siteEnergy3D(x, k);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-2*beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}

void isingLattice::metropolis3DimSweeps(double beta, double k=0.0, int sweeps=1){
    double ide; int steps = N*sweeps;
    for(int i=0; i<steps; ++i){
        int x = freeSites[lDist(*mt19937Engine)];
        ide = -siteEnergy3D(x, k);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-2*beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}

void isingLattice::metropolis3DimSweepTyp(double beta, double k=0.0){
    double ide;
    for(auto &x : freeSites){
        ide = -siteEnergy3D(x, k);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-2*beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}


void isingLattice::metropolis3DimStep(double beta, double k=0.0, int steps=1){
    double ide;
    for(int i=0; i<steps; ++i){
        int x = freeSites[lDist(*mt19937Engine)];
        ide = -siteEnergy3D(x, k);
        if (ide <=0 || rDist(*mt19937Engine) < exp(-2*beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}

void isingLattice::metropolis3DimZeroTempSweep(double k=0.0){
    double ide;
    for(auto &x : freeSites){
        ide = -siteEnergy3D(x, k);
        if (ide < 0)
            lattice[x] = -lattice[x];
    }
}

void isingLattice::flipSeriesOfSites(int x, int d){
    x = mod(x,L);
    if (d==0){
        x = x*L;
        for (int i = 0; i < L; ++i){
            for (int j = 0; j < L; j++)
            {
                lattice[x+j] = -lattice[x+j];
            }
            x += L2;
        }
    } else {
        x = x*L2;
        for (int i = 0; i < L2; ++i){
            lattice[x+i] = -lattice[x+i];
        }
    }


    // std::cout << "Next Nearest Neighbours: ";
    // for(int i=0; i<12; i++){
    //     lattice[nnn[12*x+i]] = -lattice[nnn[12*x+i]];
    //     std::cout << nnn[12*x+i] << ", ";
    // }
    // std::cout << std::endl;

    // lattice[x] = 10;

}

void isingLattice::flipPlanes(int i){
    i = mod(i,L);
    for (int x = 0; x < L; ++x){
        for (int y = 0; y < L; ++y){
            lattice[i*L2 + x*L + y] *= -1;
        }
    }
}

void isingLattice::flipPlanes(){
    int i = indexDist(*mt19937Engine);
    int j = indexDist(*mt19937Engine);
    int k = indexDist(*mt19937Engine);
    for (int x = 0; x < L; ++x){
        for (int y = 0; y < L; ++y){
            lattice[i*L2 + x*L + y] *= -1;
            lattice[x*L2 + j*L + y] *= -1;
            lattice[x*L2 + y*L + k] *= -1;
        }
    }
}


class isingLattice2D{
        private:
        const int N, L, L2;
        int *lattice; // lattice
        int *nn, *nnn; // neighbours
        std::uniform_int_distribution<> lDist;
        std::uniform_real_distribution<> rDist;
        std::mt19937 *mt19937Engine;
        void genNeighbours(void){
            for (int i = 0; i < N; ++i)
            {
                nn[4*i+0] = (mod(i,L)==0) ?  i+L-1 : i-1;
                nn[4*i+1] = (mod(i+1,L)==0) ? i+1-L : i+1;
                nn[(4*i)+2] = mod(i-L,N);
                nn[(4*i)+3] = mod(i+L,N);
            }
            for (int i = 0; i < N; i++)
            {
                nnn[4*i+0] = nn[4*nn[4*i+0]+2];
                nnn[4*i+1] = nn[4*nn[4*i+1]+2];
                nnn[4*i+2] = nn[4*nn[4*i+0]+3];
                nnn[4*i+3] = nn[4*nn[4*i+1]+3];
            }
        };
    public:
        isingLattice2D(int l, std::mt19937 *rng): N(l*l), L(l), L2(l*l), mt19937Engine(rng){
            lDist = std::uniform_int_distribution<>(0, N-1);
            lattice = new int[N];
            nn = new int[4*N];
            nnn = new int[4*N];
            genNeighbours();
        };

        void initialise(double m0){
            for(int i=0; i<N; ++i)
                lattice[i] = (rDist(*mt19937Engine) < m0) ? 1 : -1;
        }
        void metropolis2DimSweep(double, double);
        void printLattice(std::ostream &data);
        double magnetisation(void) const;
        double energy2D(double) const;
        double siteEnergy2D(int, double) const;
        void writeConfig(std::ostream &data) const;
        void flipSeriesOfSites(int, int);
        ~isingLattice2D() {
            delete[] lattice;
            delete[] nn;
            delete[] nnn;
        };
};

void isingLattice2D::writeConfig(std::ostream &data) const{
    for(int i=0; i<N; ++i){
        switch (lattice[i]){
            case 1:
                data.write("1", 1);
                break;
            case -1:
                data.write("0", 1);
                break;
            default:
                std::cerr << "Error: lattice value not 1 or -1" << std::endl;
                exit(0);
        }
    }
    data.write("\n", 1);
}

double isingLattice2D::energy2D(double k=0.0) const{
    double e = 0.0;
    for(int x=0; x< N; ++x)
        e += siteEnergy2D(x,k);
    return -e/((double) 2.0*N);
}

double isingLattice2D::magnetisation(void) const{
    double m=0.0;
    for (int i = 0; i < N; ++i) m += lattice[i];
    return m/N;
}

void isingLattice2D::printLattice(std::ostream &data){
    for(int i=0; i<N; ++i){
        switch (lattice[i]){
            case 1:
                data.write("1", 1);
                break;
            case -1:
                data.write("0", 1);
                break;
            default:
                std::cerr << "Error: lattice value not 1 or -1" << std::endl;
                exit(0);
        }
    }
    data.write("\n", 1);
}

double isingLattice2D::siteEnergy2D(int x, double k) const{
    double energy = 0.0;
    energy = -2.0*k*(lattice[nn[4*x+0]]+lattice[nn[4*x+1]]+lattice[nn[4*x+2]]+lattice[nn[4*x+3]]);
    energy += k/2.0*(lattice[nnn[4*x+0]] + lattice[nnn[4*x+1]] + lattice[nnn[4*x+2]] + lattice[nnn[4*x+3]]);
    energy += -(1.0-k)/2.0*(lattice[nn[4*x+0]]*lattice[nn[4*x+2]]*lattice[nnn[4*x+0]]
                        + lattice[nn[4*x+1]]*lattice[nn[4*x+2]]*lattice[nnn[4*x+1]]
                        + lattice[nn[4*x+0]]*lattice[nn[4*x+3]]*lattice[nnn[4*x+2]]
                        + lattice[nn[4*x+1]]*lattice[nn[4*x+3]]*lattice[nnn[4*x+3]]);
    return energy*lattice[x];
}

void isingLattice2D::metropolis2DimSweep(double beta, double k=0.0){
    double ide;
    for(int i=0; i<N; ++i){
        int x = lDist(*mt19937Engine);
        ide = -siteEnergy2D(x, k);
        if (ide <=0 || rDist(*mt19937Engine) < exp(beta*ide)){
            lattice[x] = -lattice[x];
        }
    }
}

void isingLattice2D::flipSeriesOfSites(int x, int d){
    x = mod(x,L);
    if (d==0){
        x = x*L;
        for (int i = 0; i < L; ++i){
            for (int j = 0; j < L; j++)
            {
                lattice[x+j] = -lattice[x+j];
            }
            x += L2;
        }
    } else {
        x = x*L2;
        for (int i = 0; i < L2; ++i){
            lattice[x+i] = -lattice[x+i];
        }
    }
}

#endif