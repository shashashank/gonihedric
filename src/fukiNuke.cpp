
#include "isingGonihedric.h"
#include "randutils.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <omp.h>

int main(int argc, char **argv){
    InputParser input(argc, argv);
    if(input.cmdOptionExists("-h")){
        std::cout << "Usage: " << argv[0] << " [options]\n"
        << "Options:\n"
        << "  -L <int>       Lattice size\n"
        << "  -k <double>    Coupling constant k\n"
        << "  -B <double>    Initial beta\n"
        << "  -I <double>    Beta increment\n"
        << "  -t <int>       Number of trials (optional, default 100)\n"
        << "  -s <uint64_t>  Random seed (optional)\n"
        << "  -h             Show this help message\n";
        return 0;
    }

    // std::cout << "no. of trials t = " << t << "\n";


    int L;
    const std::string &lstring = input.getCmdOption("-L");
    if (!lstring.empty()){
        L = std::stoi(lstring);
    }else{
        std::cerr << "Error: L not specified\n";
        exit(0);
    }
    std::cout << "L = " << L << "\n";

    double k;
    const std::string &kstring = input.getCmdOption("-k");
    if (!kstring.empty()){
        k = std::stod(kstring);
    }else{
        std::cerr << "Error: k not specified\n";
        exit(0);
    }
    std::cout << "k = " << k << "\n";

    double beta;
    const std::string &betastring = input.getCmdOption("-B");
    if (!betastring.empty()){
        beta = std::stod(betastring);
    }else{
        std::cerr << "Error: beta not specified\n";
        exit(0);
    }
    std::cout << "beta = " << beta << "\n";

    double increment;
    const std::string &incrementstring = input.getCmdOption("-I");
    if (!incrementstring.empty()){
        increment = std::stod(incrementstring);
    }else{
        std::cerr << "Error: increment not specified\n";
        exit(0);
    }
    std::cout << "increment = " << increment << "\n";

    double nBetas;
    const std::string &nBetasstring = input.getCmdOption("-t");
    if (!nBetasstring.empty()){
        nBetas = std::stod(nBetasstring);
    }else{
        nBetas = 200;
    }
    std::cout << "nBetas = " << nBetas << "\n";

    // alt seed 328575958951598690
    static uint64_t seed1;
    const std::string &seedstring = input.getCmdOption("-s");
    if (!seedstring.empty()){
        seed1 = std::stoull(seedstring);
    }else{
        seed1 = 328575958413625279;
    }
    // std::cout << "seed = " << seed << "\n";

    std::ofstream data("dataL"+std::to_string(L));//+"k"+std::to_string(k));
    data.setf(std::ios::fixed);
    data.precision(5);

    const char* slurm_cpus = std::getenv("SLURM_CPUS_PER_TASK");

    int nthreads;
    if (slurm_cpus != nullptr) {
        nthreads = std::atoi(slurm_cpus);
        omp_set_num_threads(nthreads);
    } else {
        nthreads = omp_get_max_threads();
    }
    std::cout << "Using " << nthreads << " threads.\n";

    randutils::seed_seq_fe128 seeder{uint32_t(seed1),uint32_t(seed1 >> 32)};
    std::vector<std::uint32_t> thread_seeds(omp_get_max_threads());
    seeder.generate(thread_seeds.begin(), thread_seeds.end());
    std::vector<std::mt19937> mt19937Engines(omp_get_max_threads());
    for (int i = 0; i < omp_get_max_threads(); ++i)
    {
        mt19937Engines[i] = std::mt19937(thread_seeds[i]);
    }

    static std::mt19937 *mt19937Engine;
    static isingLattice *lattice;
#pragma omp threadprivate(mt19937Engine, lattice)

#pragma omp parallel
{
    mt19937Engine = &mt19937Engines[omp_get_thread_num()];
    lattice = new isingLattice(L, mt19937Engine);
    lattice->initialise(0.0);
}
    // double e;
    int pTrials = 1000, lTrials = 1000;
    std::pair<double, double> mx[lTrials], my[lTrials], mz[lTrials];

    for (int i = 0; i < nBetas; i++){
        for (int j = 0; j < lTrials; j++){
            mx[j] = std::make_pair(0.0, 0.0); my[j] = std::make_pair(0.0, 0.0); mz[j] = std::make_pair(0.0, 0.0);
        }
        // e = 0.0;
#pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < pTrials; p++){
            std::pair<double, double> mFNx, mFNy, mFNz;
            
            // Equilibrate
            lattice->metropolis3DimSweeps(beta, k, 100*L*L*L);

            // Measure fuki nuke magnetisation and energy
            for (int j = 0; j < lTrials; j++){
                lattice->metropolis3DimSweeps(beta, k, 100);
                lattice->magFukiNukeX(mFNx.first, mFNx.second);
                lattice->magFukiNukeY(mFNy.first, mFNy.second);
                lattice->magFukiNukeZ(mFNz.first, mFNz.second);
# pragma omp critical
{
                mx[j].first += mFNx.first; mx[j].second += mFNx.second;
                my[j].first += mFNy.first; my[j].second += mFNy.second;
                mz[j].first += mFNz.first; mz[j].second += mFNz.second;
}
            }
        }

        // write to file
        for (int j = 0; j < lTrials; j++){
            data << beta << " " 
            << mx[j].first/(pTrials) << " "
            << mx[j].second/(pTrials) << " "
            << my[j].first/(pTrials) << " "
            << my[j].second/(pTrials) << " "
            << mz[j].first/(pTrials) << " "
            << mz[j].second/(pTrials) << "\n";
        }
        beta+=increment;
    }

#pragma omp parallel
    delete lattice;

    return 0;
}
