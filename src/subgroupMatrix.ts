// Shared ViT kernels. One 32-lane subgroup per matrix tile.
export const repeat = (n: number, fn: (i: number) => string) =>
  Array.from({ length: n }, (_, i) => fn(i)).join('\n');

export const preamble = `
enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
alias Left = subgroup_matrix_left<f16,16,16>;
alias Right = subgroup_matrix_right<f16,16,16>;
alias Acc = subgroup_matrix_result<f32,16,16>;
fn gelu(x:vec4h)->vec4h{
  let v=vec4f(x);
  // Gaussian CDF using the Abramowitz and Stegun 7.1.26 erf approximation.
  let z=abs(v)*0.70710678118;
  let t=1.0/(1.0+0.3275911*z);
  let erfc=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-z*z);
  return vec4h(v*select(0.5*erfc,1.0-0.5*erfc,v>=vec4f(0)));
}
`;

// Matrix products and implicit 3x3 convolution share the same microkernel.
// Each tile accumulates in FP32, then applies an epilogue before the half store.
type Offset = (offset: number) => string;
export function product({
  m = 32,
  n = 32,
  k,
  setup = '',
  left,
  right,
  transpose = true,
  store,
  storeRows = m,
  taps = 1,
  rowGroup = 'g.y',
  rowIndex = 'r+off/' + n + 'u',
}: {
  m?: number;
  n?: number;
  k: number;
  setup?: string;
  left: Offset;
  right: Offset;
  transpose?: boolean;
  store: string;
  storeRows?: number;
  taps?: number;
  rowGroup?: string;
  rowIndex?: string;
}) {
  const rows = (f: Offset) => repeat(m / 16, f),
    cols = (f: Offset) => repeat(n / 16, f);
  const cells = (f: (i: number, j: number) => string) => rows((i) => cols((j) => f(i, j)));
  // Store tall tiles in bands when workgroup memory limits occupancy.
  // Keep off relative to the full tile for the caller's epilogue.
  const band = (block: number) => {
    const start = block * storeRows;
    return `
 ${repeat(storeRows / 16, (i) => cols((j) => `subgroupMatrixStore<row_major>(&tmp,${i * 16 * n + j * 16}u,s${i + start / 16}_${j},${n}u);`))}
 workgroupBarrier();
 for(var at=lane*4u;at<${storeRows * n}u;at+=128u){
  let off=at+${start * n}u;
  let row=${rowIndex};let col=c+off%${n}u;
  let acc=vec4f(tmp[at],tmp[at+1],tmp[at+2],tmp[at+3]);
  ${store}
 }
 ${start + storeRows < m ? 'workgroupBarrier();' : ''}`;
  };
  return `
var<workgroup> tmp:array<f32,${storeRows * n}>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let r=(${rowGroup})*${m}u;
 let c=g.x*${n}u;
 ${setup}
 ${cells((i, j) => `var s${i}_${j}=Acc();`)}
 ${taps === 1 ? '' : 'for(var p=0u;p<9u;p++){'}
 for(var t=0u;t<${k}u;t+=16u){
  ${rows((i) => `let a${i}=subgroupMatrixLoad<Left, row_major>(&a,${left(i * 16)},STRIDE_A);`)}
  ${cols((j) => `let b${j}=subgroupMatrixLoad<Right, ${transpose ? 'col_major' : 'row_major'}>(&b,${right(j * 16)},STRIDE_B);`)}
  ${cells((i, j) => `s${i}_${j}=subgroupMatrixMultiplyAccumulate(a${i},b${j},s${i}_${j});`)}
 }
 ${taps === 1 ? '' : '}'}
 ${repeat(m / storeRows, band)}
}`;
}

export type MatrixInfo = Pick<GPUAdapterInfo, 'subgroupMinSize' | 'subgroupMaxSize'> & {
  subgroupMatrixConfigs?: readonly {
    M: number;
    N: number;
    K: number;
    componentType: string;
    resultComponentType: string;
  }[];
};

/** Browser feature name for experimental subgroup matrices. */
export const SUBGROUP_MATRIX_FEATURE = 'chromium-experimental-subgroup-matrix';

export interface MatrixRequirements {
  /** Required result component type of the 16x16 FP16 matrix multiply. */
  accumulator?: 'f16' | 'f32';
  /** Require the separate subgroup feature for kernels that use it. Defaults to true. */
  requireSubgroups?: boolean;
}

/** Check the exact 32-lane, 16x16x16 FP16 matrix configuration used by the kernels. */
export function supportsSubgroupMatrix(
  features: ReadonlySet<string>,
  info: MatrixInfo,
  { accumulator = 'f32', requireSubgroups = true }: MatrixRequirements = {},
): boolean {
  return (
    features.has('shader-f16') &&
    features.has(SUBGROUP_MATRIX_FEATURE) &&
    (!requireSubgroups || features.has('subgroups')) &&
    info?.subgroupMinSize === 32 &&
    info.subgroupMaxSize === 32 &&
    !!info.subgroupMatrixConfigs?.some(
      (c) =>
        c.M === 16 &&
        c.N === 16 &&
        c.K === 16 &&
        c.componentType === 'f16' &&
        c.resultComponentType === accumulator,
    )
  );
}
