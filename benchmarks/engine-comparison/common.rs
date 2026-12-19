use serde::Serialize;
use std::time::Instant;

pub const NAMES: [&str; 4] = ["Mountain", "Lightning Bolt", "Goblin Piker", "Hill Giant"];
pub fn card_index(name: &str) -> usize { NAMES.iter().position(|&n| n == name).expect(name) }
pub fn cast_score(name: &str) -> i64 { match name { "Lightning Bolt" => 400, "Goblin Piker" => 300, "Hill Giant" => 200, _ => panic!("unexpected spell {name}") } }
pub fn discard_score(name: &str) -> i64 { match name { "Mountain" => 40, "Lightning Bolt" => 30, "Hill Giant" => 20, "Goblin Piker" => 10, _ => panic!("unexpected discard {name}") } }

// Common fixture shuffle, independent of each engine's RNG. Used ONLY for
// initial draw-order construction, never to implement game rules.
pub struct SplitMix(pub u64);
impl SplitMix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn shuffle<T>(&mut self, a: &mut [T]) {
        for i in (1..a.len()).rev() {
            let bound = (i + 1) as u64;
            let threshold = bound.wrapping_neg() % bound;
            let j = loop { let x = self.next(); if x >= threshold { break (x % bound) as usize; } };
            a.swap(i, j);
        }
    }
}
pub fn draw_order(seed: u64, seat: usize) -> Vec<usize> {
    let mut v = [vec![0;24],vec![1;20],vec![2;12],vec![3;4]].concat();
    SplitMix(seed ^ (0x7261797472616365u64.wrapping_add(seat as u64 * 977))).shuffle(&mut v);
    v
}
pub fn invert_order(desired: &[usize], permutation: &[usize]) -> Vec<usize> {
    let mut input = vec![0; desired.len()];
    for (position, &source) in permutation.iter().enumerate() { input[source] = desired[position]; }
    input
}

#[derive(Serialize)]
pub struct GameRecord {
    pub seed: u64,
    pub winner: Option<usize>,
    pub turn: u32,
    pub life: [i64;2],
    pub decisions: usize,
    pub opening_hands: [Vec<String>;2],
    pub semantic_trace: Vec<(u32,usize,String)>,
}
pub fn record(seed:u64) -> GameRecord { GameRecord { seed, winner:None, turn:0, life:[20,20], decisions:0, opening_hands: Default::default(), semantic_trace:vec![] } }
pub fn event(row: &mut GameRecord, enabled:bool, turn:u32, seat:usize, value:String) {
    if enabled { row.semantic_trace.push((turn,seat,value)); }
}
pub fn check_hand(seed:u64, seat:usize, mut hand:Vec<String>) -> Vec<String> {
    let mut expected:Vec<_> = draw_order(seed,seat)[..7].iter().map(|&i|NAMES[i].to_owned()).collect();
    expected.sort(); hand.sort(); assert_eq!(hand,expected,"opening hand seed={seed}, seat={seat}"); hand
}
pub fn run(engine:&str, mut game:impl FnMut(u64,bool)->GameRecord) {
    let args:Vec<_>=std::env::args().collect();
    let count:usize=args.get(1).map_or("1",String::as_str).parse().unwrap();
    let start_seed:u64=args.get(2).map_or("0",String::as_str).parse().unwrap();
    let trace=args.iter().any(|s|s=="--trace");
    let warmup:usize=std::env::var("BENCH_WARMUP").unwrap_or("5".into()).parse().unwrap();
    for n in 0..warmup { std::hint::black_box(game(1_000_000+n as u64,false)); }
    let start=Instant::now();
    let mut rows=Vec::with_capacity(count);
    for n in 0..count { rows.push(game(start_seed+n as u64,trace)); }
    let seconds=start.elapsed().as_secs_f64();
    println!("{}",serde_json::json!({"engine":engine,"games":count,"seconds":seconds,
        "games_per_second":count as f64/seconds,"warmup_games":warmup,"start_seed":start_seed,
        "trace_enabled":trace,"private_view_per_decision":true,
        "decisions":rows.iter().map(|r|r.decisions).sum::<usize>(),"records":rows}));
}
