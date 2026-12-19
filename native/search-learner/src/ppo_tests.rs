use super::*;

fn synthetic() -> Data {
    let mut bytes = b"BSPPO001".to_vec();
    let push = |out: &mut Vec<u8>, x: i32| out.extend_from_slice(&x.to_le_bytes());
    push(&mut bytes, 1);
    push(&mut bytes, 2);
    for (seat, flags, menus) in [(0, 15, &[2, 3][..]), (1, 0, &[3][..])] {
        for v in [seat, flags, seat + 1, 0, 0, menus.len() as i32] {
            push(&mut bytes, v)
        }
        for &m in menus {
            push(&mut bytes, 1);
            push(&mut bytes, m);
            for _ in 0..m {
                bytes.extend_from_slice(&(1. / m as f64).to_le_bytes())
            }
            let f = |x: f32| x.to_bits() as i32;
            let roles = vec![1, 0, 0, 2, 0, 0, 0, 0, 0][..3 * m as usize].to_vec();
            let arrays = [
                vec![0, 0, 1, 2],
                vec![1, 2],
                vec![f(1.), f(1.)],
                (0..=m).collect(),
                (0..m).collect(),
                vec![f(1.); m as usize],
                vec![0, 1],
                vec![0],
                vec![f(1.)],
                roles.clone(),
                vec![1, 2, 0],
                vec![1, 1],
                vec![f(0.5)],
                vec![0, 1, 2],
                vec![0, 1, 2],
                roles,
                vec![],
                vec![],
                vec![2, 0, 0, 0],
            ];
            for arr in arrays {
                push(&mut bytes, arr.len() as i32);
                for v in arr {
                    push(&mut bytes, v)
                }
            }
        }
    }
    let mut d = Data::default();
    d.append(&bytes).unwrap();
    d
}

#[test]
fn full_sparse_actor_and_conditional_probabilities() {
    let dev = Device::Cpu;
    let mut w = Model::new();
    // Each table uses a single active channel. h1 = 2 + (3 + 1), h2 = 3,
    // global = 1 + mean(h1,h2). The second move has a weighted reference.
    for (name, n, d, weights) in [
        ("actor.node_embedding", 3, 32, vec![(1, 2.), (2, 3.)]),
        ("actor.local_embedding", 3, 32, vec![(1, 1.), (2, 2.)]),
        ("actor.context_embedding", 1, 32, vec![(0, 1.)]),
        ("actor.relation_embedding", 1, 32, vec![(0, 1.)]),
        ("actor.node_projection", 32, 32, vec![(0, 1.)]),
        ("actor.message_projection", 96, 32, vec![(32, 1.), (64, 1.)]),
        ("actor.global_projection", 96, 32, vec![(0, 1.), (32, 1.)]),
        (
            "actor.hidden",
            288,
            64,
            vec![(0, 1.), (64, 1.), (160, 0.25), (256, 1.)],
        ),
        ("actor.score", 64, 1, vec![(0, 0.25)]),
        ("identity.identity", 3, 16, vec![(1, 1.), (2, 2.)]),
        (
            "identity.node",
            89,
            16,
            vec![(0, 1.), (32, 1.), (48, 1000.)],
        ),
        ("identity.hidden", 160, 64, vec![(80, 1.)]),
        ("identity.output_layer", 64, 1, vec![(0, 0.125)]),
    ] {
        let a = Tensor::zeros([n, d], (Kind::Float, dev));
        for (i, value) in weights {
            let _ = a.get(i).get(0).fill_(value);
        }
        w.insert(format!("{name}.0"), a.set_requires_grad(true));
        w.insert(format!("{name}.1"), Tensor::zeros([d], (Kind::Float, dev)));
    }
    let data = synthetic();
    let batch = Batch::new(&data, &[1, 0], dev);
    assert_eq!(
        Vec::<f32>::try_from(batch.logits(&w)).unwrap(),
        vec![4.4375, 3.03125, 0.5, 4.4375, 3.03125, 4.4375, 3.03125, 0.5]
    );
    let chosen = batch.chosen(batch.old_log());
    assert!((chosen.double_value(&[0]) + 3f64.ln()).abs() < 1e-6);
    assert!((chosen.double_value(&[1]) + 6f64.ln()).abs() < 1e-6);
    assert_eq!(batch.kl(batch.old_log()).abs().max().double_value(&[]), 0.);
    let logp = batch.logp(&w);
    for (start, len) in [(0, 3), (3, 2), (5, 3)] {
        let sum = logp
            .narrow(0, start, len)
            .exp()
            .sum(Kind::Float)
            .double_value(&[]);
        assert!((sum - 1.).abs() < 1e-6)
    }
    batch.chosen(&logp).sum(Kind::Float).backward();
    let grad = w["identity.node.0"].grad();
    assert!(grad.get(32).abs().max().double_value(&[]) > 0.);
    assert_eq!(grad.narrow(0, 48, 41).abs().max().double_value(&[]), 0.);
}

#[test]
fn rejecting_trial_keeps_weights_and_moments() {
    let mut accepted = Adam::fresh(Tensor::from_slice(&[1f32, -1.]), 0.01);
    accepted.w.square().sum(Kind::Float).backward();
    accepted.update().unwrap();
    let mut retry = accepted.trial();
    retry.w.sum(Kind::Float).backward();
    retry.update().unwrap();
    assert_eq!(accepted.step, 1);
    assert!(!accepted.w.equal(&retry.w));
    accepted.w.sum(Kind::Float).backward();
    accepted.update().unwrap();
    assert!(accepted.w.equal(&retry.w));
}

#[test]
#[ignore = "requires a scratch directory with Control weights and committed game traces"]
fn replay_batch_from_environment() {
    tch::manual_seed(43);
    let test = std::env::var_os("PPO_TEST_BATCH").expect("PPO_TEST_BATCH");
    let root = PathBuf::from(test);
    let mut games = std::fs::read_dir(root.join("games"))
        .unwrap()
        .map(|x| x.unwrap().path())
        .filter(|p| {
            p.to_string_lossy().ends_with(".ppo") || p.to_string_lossy().ends_with(".ppo.gz")
        })
        .collect::<Vec<_>>();
    games.sort();
    let parent = root.join("parent");
    let out = root.join("out");
    let first = train(
        &parent.join("assets"),
        &parent,
        &out,
        &games,
        1,
        Device::Cpu,
    )
    .unwrap();
    assert!(first["step"].as_u64().unwrap() >= 2);
    let layout = Layout::actor(&parent.join("assets")).unwrap();
    let initial = layout.read(&parent.join("assets"), Device::Cpu).unwrap();
    let (v, w) = layout.critic(&initial);
    let (a, c) = adam::load(&out, &initial, &layout, &v, w, 2).unwrap();
    assert_eq!(a.step, c.step);
    assert!(!a.w.equal(&initial));
    eprintln!("{first}");
}

#[test]
fn deployed_scores_keep_gpu_jacobian_without_using_old_probabilities() {
    let data = synthetic();
    let b = Batch::new(&data, &[1, 0], Device::Cpu);
    let native = [1.0f32, 2., -0.5, 0.2, 0.1, 1., -1., 1.5];
    let scores =
        Tensor::from_slice(&[0.9f32, 2.1, -0.5, 0.2, 0.1, 1., -1., 1.5]).set_requires_grad(true);
    let exact = Tensor::from_slice(&native).set_requires_grad(true);
    let a = b.deployed_logp(&scores, &native);
    let r = b.logp_from(&exact);
    assert!(a.equal(&r));
    assert!(!a.equal(b.old_log()));
    b.chosen(&a).sum(Kind::Float).backward();
    b.chosen(&r).sum(Kind::Float).backward();
    assert!(scores.grad().equal(&exact.grad()));
    assert!(scores.grad().abs().max().double_value(&[]) > 0.1);
}
#[test]
fn replay_adapter_unpacks_sparse_and_fractional_graph_arrays() {
    let data = synthetic();
    let mut rec = crate::encoder::Record::default();
    rec.fill(&data, &data.graphs[0]);
    assert_eq!(rec.i(0), [0, 0, 1, 2]);
    assert_eq!(rec.i(1), [1, 2]);
    assert_eq!(rec.f(2), [1., 1.]);
    assert_eq!(rec.i(3), [0, 1, 2]);
    assert_eq!(rec.f(12), [0.5]);
    rec.fill(&data, &data.graphs[1]);
    assert_eq!(rec.i(3), [0, 1, 2, 3]);
    assert_eq!(rec.f(5), [1., 1., 1.]);
    assert_eq!(rec.i(9), data.graphs[1].i(9));
}
