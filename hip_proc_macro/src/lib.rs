use quote::{ToTokens, quote};
use rustc_hash::FxHashSet;
use syn::{
    ForeignItem, ForeignItemFn, Item, ItemForeignMod, ItemStruct, Pat, PatIdent, PatType, Token,
    bracketed, parse::Parse, parse_macro_input, parse_quote, punctuated::Punctuated,
};

const HIP_RUNTIME_API_RS: &'static str = include_str!("hip_runtime.rs");

#[proc_macro]
pub fn hip_nonfunction_declarations(_: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let mut module = syn::parse_str::<syn::File>(HIP_RUNTIME_API_RS).unwrap();
    module.items = module
        .items
        .into_iter()
        .filter_map(|item| match item {
            Item::ForeignMod(_) => None,
            mut item => {
                if let Item::Struct(ItemStruct { attrs, ident, .. }) = &mut item {
                    if ident == "hipError_t" {
                        attrs.push(parse_quote!(#[derive(Debug)]));
                    }
                }
                Some(item)
            }
        })
        .collect();
    module.into_token_stream().into()
}

struct FunctionState {
    ignore_fns: FxHashSet<syn::Ident>,
}

impl FunctionState {
    fn new(input: FunctionInput) -> Self {
        Self {
            ignore_fns: input.ignore_fns.into_iter().collect(),
        }
    }
}

struct FunctionInput {
    ignore_fns: Punctuated<syn::Ident, Token![,]>,
}

impl Parse for FunctionInput {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        let ignore_fns_buffer;
        bracketed!(ignore_fns_buffer in input);
        let ignore_fns = ignore_fns_buffer.parse_terminated(syn::Ident::parse, Token![,])?;
        Ok(Self { ignore_fns })
    }
}

fn collect_fns(
    state: FunctionState,
    module: syn::File,
    fn_idents: &mut Vec<syn::Ident>,
    fn_inputs: &mut Vec<Punctuated<syn::FnArg, Token![,]>>,
    fn_outputs: &mut Vec<syn::ReturnType>,
) {
    for item in module.items {
        match item {
            Item::ForeignMod(ItemForeignMod { mut items, .. }) => match items.pop().unwrap() {
                ForeignItem::Fn(ForeignItemFn { sig, .. }, ..) => {
                    if !state.ignore_fns.contains(&sig.ident) {
                        fn_idents.push(sig.ident);
                        fn_inputs.push(sig.inputs);
                        fn_outputs.push(sig.output);
                    }
                }
                _ => unreachable!(),
            },
            _ => {}
        }
    }
}

#[proc_macro]
pub fn hip_function_declarations(tokens: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = parse_macro_input!(tokens as FunctionInput);
    let module = syn::parse_str::<syn::File>(HIP_RUNTIME_API_RS).unwrap();
    let state = FunctionState::new(input);
    let mut fn_idents = Vec::new();
    let mut fn_inputs = Vec::new();
    let mut fn_outputs = Vec::new();
    collect_fns(
        state,
        module,
        &mut fn_idents,
        &mut fn_inputs,
        &mut fn_outputs,
    );
    let fn_input_symbols = fn_inputs
        .iter()
        .map(|inputs| {
            inputs
                .iter()
                .map(|arg| match arg {
                    syn::FnArg::Typed(PatType { pat, .. }) => match &**pat {
                        Pat::Ident(PatIdent { ident, .. }) => ident,
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    quote! {
        #(#[inline]
        pub fn #fn_idents(#fn_inputs) #fn_outputs {
            #[cfg(debug_assertions)]
            let #fn_idents = if let Some(#fn_idents) = HIP_RUNTIME.#fn_idents {
                #fn_idents
            } else {
                panic!("Failed to load function {}", stringify!(#fn_idents));
            };
            #[cfg(not(debug_assertions))]
            let #fn_idents = HIP_RUNTIME.#fn_idents.unwrap();
            unsafe { #fn_idents(#(#fn_input_symbols),*) }
        })*
    }
    .into()
}

#[proc_macro]
pub fn hip_runtime_api(tokens: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = parse_macro_input!(tokens as FunctionInput);
    let module = syn::parse_str::<syn::File>(HIP_RUNTIME_API_RS).unwrap();
    let state = FunctionState::new(input);
    let mut fn_idents = Vec::new();
    let mut fn_inputs = Vec::new();
    let mut fn_outputs = Vec::new();
    collect_fns(
        state,
        module,
        &mut fn_idents,
        &mut fn_inputs,
        &mut fn_outputs,
    );
    quote! {
        pub struct HipRuntime {
            lib: libloading::Library,
            compatibility: Compatibility,
            #(#fn_idents: Option<unsafe extern "C" fn(#fn_inputs) #fn_outputs>,)*
        }
        impl HipRuntime {
            fn new() -> Self {
                let lib = load_library();
                #(let #fn_idents = unsafe {
                    lib.get::<unsafe extern "C" fn(#fn_inputs) #fn_outputs>(stringify!(#fn_idents).as_bytes()).map(|s| *s)
                }.ok();)*
                let compatibility = Compatibility::new(&lib, hipRuntimeGetVersion);
                Self { lib, compatibility, #(#fn_idents),* }
            }
        }
    }.into()
}
