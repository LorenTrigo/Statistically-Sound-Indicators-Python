/* Reference harness for C_PROGRAMS/MISC/BREAK_MEAN.CPP and PART.CPP.

   Those files have no main and BREAK_MEAN.CPP's break_mean() expects VarScreen's
   environment.  This file supplies that environment (audit to stdout, the
   database globals, no escape key) and #includes the two files unchanged.
   U_test, qsortdsi, fast_unif and unifrand_fast are linked from Masters' own
   C_PROGRAMS/Single/STATS.CPP, QSORTD.CPP and C_PROGRAMS/ROC/RAND32.CPP.

   Usage (data file: a header line of names, then one row of numbers per case):
     harness part  FILE NPART
     harness crit  FILE COLUMN MIN_RECENT MAX_RECENT COMP_OR_LAG MULT_VS_DEP NREPS
     harness break FILE MIN_RECENT MAX_RECENT COMP_OR_LAG MULT_VS_DEP MCPT_REPS THREADS
*/

#include <windows.h>
#include <process.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#define MALLOC malloc
#define FREE free
#define MEMTEXT(x)
#define MAX_THREADS 64
#define ERROR_INSUFFICIENT_MEMORY 1
#define ERROR_ESCAPE 2

extern double U_test ( int n1 , double *x1 , int n2 , double *x2 , int *iwork , double *work , double *z ) ;
extern void qsortdsi ( int first , int last , double *data , int *slave ) ;
extern double fast_unif ( int *iparam ) ;
extern double unifrand_fast () ;

static void audit ( const char *msg ) { printf ( "%s\n" , msg ) ; }
static int user_pressed_escape () { return 0 ; }
static int escape_key_pressed = 0 ;
static int max_threads_limit = 1 ;
static int n_cases, n_vars ;
static double *database ;
static char **var_names ;

#include "../C_PROGRAMS/MISC/BREAK_MEAN.CPP"
#include "../C_PROGRAMS/MISC/PART.CPP"

static void read_data ( const char *fname )
{
   FILE *fp ;
   static char line[1000000] ;
   char *tok, *ctx ;
   int cap = 1000, n ;

   fopen_s ( &fp , fname , "rt" ) ;
   assert ( fp != NULL ) ;
   fgets ( line , sizeof(line) , fp ) ;
   var_names = (char **) malloc ( 10000 * sizeof(char *) ) ;
   n_vars = 0 ;
   for (tok=strtok_s(line," \t\r\n",&ctx) ; tok!=NULL ; tok=strtok_s(NULL," \t\r\n",&ctx))
      var_names[n_vars++] = _strdup ( tok ) ;
   database = (double *) malloc ( cap * n_vars * sizeof(double) ) ;
   n_cases = 0 ;
   while (fgets ( line , sizeof(line) , fp )) {
      if (n_cases == cap) {
         cap *= 2 ;
         database = (double *) realloc ( database , cap * n_vars * sizeof(double) ) ;
         }
      n = 0 ;
      for (tok=strtok_s(line," \t\r\n",&ctx) ; tok!=NULL ; tok=strtok_s(NULL," \t\r\n",&ctx))
         database[n_cases*n_vars+n++] = strtod ( tok , NULL ) ;
      if (n == 0)
         continue ;
      assert ( n == n_vars ) ;
      ++n_cases ;
      }
   fclose ( fp ) ;
}

int main ( int argc , char *argv[] )
{
   int i, j, k, irep, nreps, ibreak, *iwork, *bins, *shuffle_index, npart ;
   double crit, *dwork, *bnds, *col ;

   read_data ( argv[2] ) ;

   if (! strcmp ( argv[1] , "part" )) {
      npart = atoi ( argv[3] ) ;
      col = (double *) malloc ( n_cases * sizeof(double) ) ;
      for (i=0 ; i<n_cases ; i++)
         col[i] = database[i*n_vars] ;
      bnds = (double *) malloc ( (npart > n_cases ? npart : n_cases) * sizeof(double) ) ;
      bins = (int *) malloc ( n_cases * sizeof(int) ) ;
      partition ( n_cases , col , &npart , bnds , bins ) ;
      printf ( "npart %d\n" , npart ) ;
      for (i=0 ; i<npart ; i++)
         printf ( "%.17g\n" , bnds[i] ) ;
      for (i=0 ; i<n_cases ; i++)
         printf ( "%d\n" , bins[i] ) ;
      }

   else if (! strcmp ( argv[1] , "crit" )) {
      int varnum = atoi ( argv[3] ) , min_recent = atoi ( argv[4] ) , max_recent = atoi ( argv[5] ) ;
      int comp = atoi ( argv[6] ) , mult = atoi ( argv[7] ) ;
      nreps = atoi ( argv[8] ) ;
      iwork = (int *) malloc ( n_cases * sizeof(int) ) ;
      dwork = (double *) malloc ( 2 * n_cases * sizeof(double) ) ;
      shuffle_index = (int *) malloc ( n_cases * sizeof(int) ) ;
      for (i=0 ; i<n_cases ; i++)
         shuffle_index[i] = i ;
      for (irep=0 ; irep<=nreps ; irep++) {
         ibreak = -1 ;
         if (mult) {
            if (irep) {   // The same shuffle as break_mean()
               i = n_cases ;
               while (i > 1) {
                  j = (int) (unifrand_fast () * i) ;
                  if (j >= i)
                     j = i - 1 ;
                  k = shuffle_index[--i] ;
                  shuffle_index[i] = shuffle_index[j] ;
                  shuffle_index[j] = k ;
                  }
               }
            crit = compute_break_mean ( n_cases , n_vars , varnum , min_recent , max_recent , comp ,
                                        irep ? shuffle_index : NULL , database , &ibreak , iwork , dwork ) ;
            }
         else
            crit = compute_break_mean_corr ( n_cases , n_vars , varnum , min_recent , max_recent , comp ,
                                             irep , database , &ibreak , iwork , dwork ) ;
         printf ( "%d %.17g %d\n" , irep , crit , ibreak ) ;
         }
      }

   else if (! strcmp ( argv[1] , "break" )) {
      int *preds = (int *) malloc ( n_vars * sizeof(int) ) ;
      for (i=0 ; i<n_vars ; i++)
         preds[i] = i ;
      max_threads_limit = atoi ( argv[8] ) ;
      return break_mean ( n_vars , preds , atoi ( argv[3] ) , atoi ( argv[4] ) , atoi ( argv[5] ) ,
                          atoi ( argv[6] ) , atoi ( argv[7] ) ) ;
      }

   return 0 ;
}
