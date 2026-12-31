/** A&S 7.1.26, bounded absolute erf approximation error (~1.5e-7). */
export const erfApproxWgsl = `
fn erfApprox(x:f32)->f32 {
  let t=1.0/(1.0+0.3275911*abs(x));
  let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
  return sign(x)*(1.0-p*exp(-x*x));
}`;
