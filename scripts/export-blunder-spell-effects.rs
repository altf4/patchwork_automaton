//! Built as a standalone example against the exact RustMage catalogue revision.
use rustmage::{CATALOGUE_VERSION, Card};
use rustmage_core::cards::{
    AmountValue, CreatureFilter, CreaturePowerDamageRecipients, Effect, Instruction,
    StaticAbilityFragment, TargetPlan, TargetRule, TargetSpec, TargetZone, TriggerCondition,
    generated::catalogue,
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, env, error::Error, fmt::Debug, fs::File, io::BufWriter};

fn target_zone(zone: TargetZone) -> &'static str {
    match zone {
        TargetZone::Battlefield => "battlefield",
        TargetZone::Graveyard => "graveyard",
    }
}

fn rule_zones(rule: TargetRule, zones: &mut BTreeSet<&'static str>) {
    use TargetRule::*;
    let zone = match rule {
        OtherThanEventObject { base, .. }
        | ManaValueExactly { base, .. }
        | ManaValueAtMost { base, .. }
        | Grouped { base, .. }
        | Filtered { base, .. } => return rule_zones(*base, zones),
        Union(rules) => {
            for rule in rules {
                rule_zones(*rule, zones);
            }
            return;
        }
        None => return,
        Object { zone, .. } | DamagedPlayerObject { zone, .. } => target_zone(zone),
        Creature | CreatureOrVehicle { .. } | DefendingCreature | DamagedPlayerPermanent { .. } => {
            "battlefield"
        }
        GraveCreatureEnteredThisTurn
        | GraveCreatureSourcePower { .. }
        | GraveCreaturePower { .. }
        | DamagedPlayerNonlandPermanentCard => "graveyard",
        LinkedExileCreature { .. }
        | FaceUpExiledCard { .. }
        | OwnedExileWithFlashback
        | ExileWithWarp => "exile",
        Player { .. } => "player",
        Any => "any",
        Spell
        | YourSpell
        | SingleTargetStackObject
        | Ability
        | YourAbility
        | TriggeredAbility { .. }
        | YourSpellKinds { .. }
        | YourAbilityFromSourceKinds { .. }
        | CreatureOrLegendarySpell
        | SpellTargetsControlledArtifactOrCreature
        | SpellKinds { .. }
        | SpellKindsControlled { .. }
        | SpellCharacteristics { .. } => "stack",
    };
    zones.insert(zone);
}

fn battlefield_own_only(rule: TargetRule) -> bool {
    use TargetRule::*;
    match rule {
        OtherThanEventObject { base, .. }
        | ManaValueExactly { base, .. }
        | ManaValueAtMost { base, .. }
        | Grouped { base, .. }
        | Filtered { base, .. } => battlefield_own_only(*base),
        Union(rules) => !rules.is_empty() && rules.iter().all(|rule| battlefield_own_only(*rule)),
        Object {
            zone: TargetZone::Battlefield,
            relation,
            ..
        }
        | CreatureOrVehicle { relation } => relation == 0,
        _ => false,
    }
}

fn branch(targets: TargetPlan, program: &[Instruction]) -> Value {
    let specs = match &targets {
        TargetPlan::Single(spec) if spec.max == 0 => &[],
        TargetPlan::Single(spec) => std::slice::from_ref(spec),
        TargetPlan::Groups(specs) => specs,
    };
    let mut target_zones = BTreeSet::new();
    let target_groups = specs
        .iter()
        .map(|TargetSpec { rule, min, max }| {
            let mut zones = BTreeSet::new();
            rule_zones(*rule, &mut zones);
            target_zones.extend(zones.iter().copied());
            json!({
                "zones": zones, "rule": name(rule), "minimum": min, "maximum": max,
                "own_only": battlefield_own_only(*rule),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "targets": name(targets), "target_zones": target_zones, "target_groups": target_groups,
        "program": program.iter().map(instruction).collect::<Vec<_>>(),
    })
}

fn name(value: impl Debug) -> String {
    format!("{value:?}")
}

fn amount(value: AmountValue) -> Value {
    match value {
        AmountValue::Fixed(fixed) => json!(fixed),
        _ => json!(name(value)),
    }
}

fn creature_filter(filter: CreatureFilter) -> Value {
    let CreatureFilter {
        relation,
        other,
        subtype,
        keyword,
        attacking,
        tokens,
        artifact,
    } = filter;
    json!({ "relation": relation, "other": other, "subtype": subtype, "keyword": keyword,
        "attacking": attacking, "tokens": tokens, "artifact": artifact })
}

fn signed_stat(stat: i128) -> Option<i64> {
    i64::try_from(stat).ok()
}

fn with_role(mut instruction: Value, token: Card) -> Value {
    let catalogue = catalogue();
    let definition = catalogue.definitions[token.index()];
    let rules = catalogue.rules[token.index()].extras;
    let aura = rules.aura;
    let bonus = aura.map(|aura| aura.bonus);
    let has_other_effects = !definition.triggers.is_empty()
        || !definition.activated.is_empty()
        || !rules.live_static_effects.is_empty()
        || !rules.static_modifiers.is_empty()
        || rules.base_stat_setter.is_some()
        || rules
            .static_ability_groups
            .iter()
            .flat_map(|group| group.fragments)
            .any(|fragment| {
                !matches!(
                    fragment,
                    StaticAbilityFragment::AttachmentStats(_)
                        | StaticAbilityFragment::AttachmentKeywords(_)
                )
            });
    instruction["token"] = json!(token.identity());
    instruction["role"] = json!(rules.role.map(name));
    instruction["power"] = json!(bonus.and_then(|value| signed_stat(value.stats.power)));
    instruction["toughness"] = json!(bonus.and_then(|value| signed_stat(value.stats.toughness)));
    instruction["keywords"] = json!(bonus.map(|value| value.keywords));
    instruction["aura_kinds"] = json!(aura.map(|spec| spec.kinds));
    instruction["aura_relation"] = json!(aura.map(|spec| spec.relation));
    instruction["token_colors"] = json!(token.colors());
    instruction["has_other_effects"] = json!(has_other_effects);
    instruction
}

macro_rules! op {
    ($variant:ident $(, $field:ident : $value:expr)* $(,)?) => {
        json!({ "op": stringify!($variant) $(, stringify!($field): $value)* })
    };
}

fn instruction(step: &Instruction) -> Value {
    use Instruction::*;
    match *step {
        Damage(value) => op!(Damage, amount: value),
        DamageScaled(value) => op!(DamageScaled, amount: amount(value)),
        DamageDivided { total } => op!(DamageDivided, total: total),
        DamageDividedScaled(value) => op!(DamageDividedScaled, amount: amount(value)),
        DamageByGroup { first, other } => op!(DamageByGroup, first: first, other: other),
        DamageTargetAndController {
            damage,
            controller_damage,
        } => op!(DamageTargetAndController, damage: damage, controller_damage: controller_damage),
        DamageWithController {
            damage,
            controller_damage,
        } => op!(DamageWithController, damage: damage, controller_damage: controller_damage),
        DamageWithControllerScaled {
            damage,
            controller_damage,
        } => {
            op!(DamageWithControllerScaled, damage: damage, controller_damage: amount(controller_damage))
        }
        DamagePlayerCreatures { players, amount } => {
            op!(DamagePlayerCreatures, players: name(players), amount: amount)
        }
        DamageBattlefield {
            filters,
            players,
            amount,
        } => op!(DamageBattlefield, filters: filters, players: players.map(name), amount: amount),
        DamageBattlefieldScaled {
            filters,
            amount: value,
        } => op!(DamageBattlefieldScaled, filters: filters, amount: amount(value)),
        DamageBattlefieldAndTargets {
            filters,
            players,
            amount,
            target_amount,
        } => op!(DamageBattlefieldAndTargets, filters: filters, players: players.map(name),
                amount: amount, target_amount: target_amount),
        DamageBattlefieldExceptSubtype {
            filters,
            excluded_subtype,
            players,
            amount,
        } => {
            op!(DamageBattlefieldExceptSubtype, filters: filters, excluded_subtype: excluded_subtype,
                players: players.map(name), amount: amount)
        }
        DamageCreaturesExceptControlledTokens(amount) => {
            op!(DamageCreaturesExceptControlledTokens, amount: amount)
        }
        DamageCreaturesByOutlaw { outlaw, amount } => {
            op!(DamageCreaturesByOutlaw, outlaw: outlaw, amount: amount)
        }
        DamagePlayersScaled(players, value) => {
            op!(DamagePlayersScaled, players: name(players), amount: amount(value))
        }
        Fight { source, recipient } => op!(Fight, source: source, recipient: recipient),
        FightForExcess { source, recipient } => {
            op!(FightForExcess, source: source, recipient: recipient)
        }
        GroupPowerDamage { source, recipient } => {
            op!(GroupPowerDamage, source: source, recipient: recipient)
        }
        GroupsPowerDamage { sources, recipient } => {
            op!(GroupsPowerDamage, sources: sources, recipient: recipient)
        }
        CreaturePowerDamageAny { source, recipient } => {
            op!(CreaturePowerDamageAny, source: source, recipient: recipient)
        }
        CreaturePowerDamageBatch { source, recipients } => {
            let (scope, group) = match recipients {
                CreaturePowerDamageRecipients::OtherCreatures => ("OtherCreatures", None),
                CreaturePowerDamageRecipients::TargetGroup(group) => ("TargetGroup", Some(group)),
                CreaturePowerDamageRecipients::TargetGroupAndSelf(group) => {
                    ("TargetGroupAndSelf", Some(group))
                }
            };
            op!(CreaturePowerDamageBatch, source: source, recipients: name(recipients),
                recipient_scope: scope, recipient_group: group)
        }
        PowerDamage { source, recipient } => op!(PowerDamage, source: source, recipient: recipient),
        ScaledPowerDamage {
            source,
            recipient,
            factor,
        } => op!(ScaledPowerDamage, source: source, recipient: recipient, factor: factor),
        PermanentsDealPowerDamage {
            filters,
            exclude_source,
        } => op!(PermanentsDealPowerDamage, filters: filters, exclude_source: exclude_source),
        PermanentsDealFixedDamage {
            filters,
            exclude_source,
            amount,
        } => {
            op!(PermanentsDealFixedDamage, filters: filters, exclude_source: exclude_source, amount: amount)
        }
        MoveBattlefield { filters, exile } => op!(MoveBattlefield, filters: filters, exile: exile),
        ReturnBattlefield {
            filters,
            attacking,
            players,
        } => {
            op!(ReturnBattlefield, filters: filters, attacking: attacking, players: players.map(name))
        }
        ReturnBattlefieldCountOpposingControllers(filters) => {
            op!(ReturnBattlefieldCountOpposingControllers, filters: filters)
        }
        ReturnCreaturesWithoutSubtype(subtype) => {
            op!(ReturnCreaturesWithoutSubtype, subtype: subtype)
        }
        ReturnCreaturesWithoutSubtypes(subtypes) => {
            op!(ReturnCreaturesWithoutSubtypes, subtypes: subtypes)
        }
        ReturnToHandOrSkip { skip } => op!(ReturnToHandOrSkip, skip: skip),
        BlinkUntilEndStep { under_owner } => op!(BlinkUntilEndStep, under_owner: under_owner),
        BlinkExiledTargetsUntilEndStep => op!(BlinkExiledTargetsUntilEndStep),
        BlinkUntilEndStepWithCounter {
            counter,
            actual_exile_only,
        } => {
            op!(BlinkUntilEndStepWithCounter, counter: counter, actual_exile_only: actual_exile_only)
        }
        DestroyTargetsUnlessGreaterCreaturePower => op!(DestroyTargetsUnlessGreaterCreaturePower),
        DestroyCreaturesByToughness { maximum, remember } => {
            op!(DestroyCreaturesByToughness, maximum: amount(maximum), remember: remember)
        }
        DestroyCreaturesWithoutKinds(kinds) => op!(DestroyCreaturesWithoutKinds, kinds: kinds),
        DestroyCreaturesWithPowerAtLeast(minimum) => {
            op!(DestroyCreaturesWithPowerAtLeast, minimum: minimum)
        }
        DestroyManaValue { kinds, maximum } => {
            op!(DestroyManaValue, kinds: kinds, maximum: amount(maximum))
        }
        DestroyManaValueExactly {
            kinds,
            amount: value,
        } => op!(DestroyManaValueExactly, kinds: kinds, amount: amount(value)),
        DestroyCounted { kinds } => op!(DestroyCounted, kinds: kinds),
        Grow {
            subject,
            power,
            toughness,
        } => op!(Grow, subject: name(subject), power: power, toughness: toughness),
        GrowScaled {
            subject,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowScaled, subject: name(subject), amount: amount(value), power: power, toughness: toughness)
        }
        GrowResolved {
            subject,
            value,
            power,
            toughness,
        } => {
            op!(GrowResolved, subject: name(subject), value: name(value), power: power, toughness: toughness)
        }
        GrowPlayerCreatures {
            players,
            power,
            toughness,
        } => op!(GrowPlayerCreatures, players: name(players), power: power, toughness: toughness),
        GrowCreatures {
            filter,
            power,
            toughness,
        } => {
            op!(GrowCreatures, filter: creature_filter(filter), power: power, toughness: toughness)
        }
        GrowPermanentGroup {
            filters,
            power,
            toughness,
        } => op!(GrowPermanentGroup, filters: filters, power: power, toughness: toughness),
        GrowPermanentGroupScaled {
            filters,
            exclude_source,
            amount: value,
        } => {
            op!(GrowPermanentGroupScaled, filters: filters, exclude_source: exclude_source, amount: amount(value))
        }
        GrowFilteredScaled {
            filter,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowFilteredScaled, filter: name(filter), amount: amount(value), power: power, toughness: toughness)
        }
        GrowCreaturesScaled {
            filter,
            excluding_subtype,
            amount: value,
            power,
            toughness,
        } => {
            op!(GrowCreaturesScaled, filter: creature_filter(filter), excluding_subtype: excluding_subtype,
                amount: amount(value), power: power, toughness: toughness)
        }
        TargetStatsUntilNextTurn { power, toughness } => {
            op!(TargetStatsUntilNextTurn, power: power, toughness: toughness)
        }
        SetBaseStats {
            subject,
            power,
            toughness,
        } => {
            op!(SetBaseStats, subject: name(subject), power: power.and_then(signed_stat),
                toughness: toughness.and_then(signed_stat))
        }
        SetBaseStatsPermanent {
            subject,
            power,
            toughness,
        } => {
            op!(SetBaseStatsPermanent, subject: name(subject), power: power.and_then(signed_stat),
                toughness: toughness.and_then(signed_stat))
        }
        CreatureStatsUntilNextTurn {
            filter,
            power,
            toughness,
        } => {
            op!(CreatureStatsUntilNextTurn, filter: creature_filter(filter), power: power, toughness: toughness)
        }
        ModifyPlayerCreatures {
            players,
            power,
            toughness,
            keywords,
        } => {
            op!(ModifyPlayerCreatures, players: name(players), power: power, toughness: toughness, keywords: keywords)
        }
        ModifyPlayerCreaturesScaled {
            players,
            value,
            power_per_count,
            toughness_per_count,
            create_if_at_least,
        } => op!(ModifyPlayerCreaturesScaled, players: name(players), value: name(value),
                power_per_count: power_per_count, toughness_per_count: toughness_per_count,
                create_if_at_least: create_if_at_least.map(|(minimum, token, count)| (minimum, token.identity(), count))),
        GrantKeywords { subject, keywords } => {
            op!(GrantKeywords, subject: name(subject), keywords: keywords)
        }
        GrantKeywordsUntilNextTurn { subject, keywords } => {
            op!(GrantKeywordsUntilNextTurn, subject: name(subject), keywords: keywords)
        }
        RemovePermanentGroupKeywords { filters, keywords } => {
            op!(RemovePermanentGroupKeywords, filters: filters, keywords: keywords)
        }
        RemovePlayerCreatureKeywords { players, keywords } => {
            op!(RemovePlayerCreatureKeywords, players: name(players), keywords: keywords)
        }
        PutCounters {
            subject,
            kind,
            amount,
        } => op!(PutCounters, subject: name(subject), kind: kind, amount: amount),
        PutCountersScaled {
            subject,
            kind,
            amount: value,
        } => op!(PutCountersScaled, subject: name(subject), kind: kind, amount: amount(value)),
        PutCountersOnTargetGroup {
            group,
            kind,
            amount,
        } => op!(PutCountersOnTargetGroup, group: group, kind: kind, amount: amount),
        PutCreatureCounters {
            filter,
            kind,
            amount,
        } => op!(PutCreatureCounters, filter: creature_filter(filter), kind: kind, amount: amount),
        PutCountersOnTargetsByController {
            relation,
            kind,
            amount,
        } => {
            op!(PutCountersOnTargetsByController, relation: name(relation), kind: kind, amount: amount)
        }
        PutPlayerCreatureCounters {
            players,
            kind,
            amount,
        } => op!(PutPlayerCreatureCounters, players: name(players), kind: kind, amount: amount),
        DistributeCounters { total, kind } => op!(DistributeCounters, total: total, kind: kind),
        DistributeCountersX { kind } => op!(DistributeCountersX, kind: kind),
        DistributeCountersAmongPermanents {
            total,
            kind,
            filter,
        } => op!(DistributeCountersAmongPermanents, total: total, kind: kind, filter: filter),
        PutRememberedPermanentCounters { kind, amount } => {
            op!(PutRememberedPermanentCounters, kind: kind, amount: amount)
        }
        Reflexive { ability } => op!(Reflexive, ability: ability),
        ReflexiveFight => op!(ReflexiveFight),
        CreateRole { token, subject } => with_role(op!(CreateRole, subject: name(subject)), token),
        CreateRoleReflexive { token, ability } => with_role(
            op!(CreateRoleReflexive, subject: "Targets", ability: ability),
            token,
        ),
        CreateRolesMatching { token, filter } => with_role(
            op!(CreateRolesMatching, filter: creature_filter(filter)),
            token,
        ),
        ReflexiveForExcessDamage { ability } => op!(ReflexiveForExcessDamage, ability: ability),
        ReflexiveSacrificedPower { ability } => op!(ReflexiveSacrificedPower, ability: ability),
        MayDiscardNonlandReflexive(ability) => op!(MayDiscardNonlandReflexive, ability: ability),
        MayDiscardAnyReflexive(ability) => op!(MayDiscardAnyReflexive, ability: ability),
        DiscardOneReflexiveManaValue(ability) => {
            op!(DiscardOneReflexiveManaValue, ability: ability)
        }
        DiscardOneNonlandReflexive(ability) => op!(DiscardOneNonlandReflexive, ability: ability),
        DiscardTwoNonlandReflexive(ability) => op!(DiscardTwoNonlandReflexive, ability: ability),
        DiscardExactlyReflexiveManaValue { amount, ability } => {
            op!(DiscardExactlyReflexiveManaValue, amount: amount, ability: ability)
        }
        ChooseObjects {
            kind,
            players,
            filter,
            amount,
            optional_skip,
        } => op!(ChooseObjects, kind: name(kind), players: name(players), filter: filter,
                amount: amount, optional_skip: optional_skip),
        ChooseHalf { kind } => op!(ChooseHalf, kind: name(kind), players: "Each"),
        ChooseHalfRoundedUp {
            players,
            kind,
            filter,
        } => {
            op!(ChooseHalfRoundedUp, players: name(players), kind: name(kind), filter: filter)
        }
        SelectGroup(group) => op!(SelectGroup, group: group),
        IfGift { promised, skip } => op!(IfGift, promised: promised, skip: skip),
        If { guard, skip } => op!(If, guard: name(guard), skip: skip),
        IfAmountAtLeast {
            value,
            minimum,
            skip,
        } => {
            op!(IfAmountAtLeast, value: amount(value), minimum: u64::try_from(minimum).ok(), skip: skip)
        }
        Skip(skip) => op!(Skip, skip: skip),
        IfKicked { skip } => op!(IfKicked, skip: skip),
        IfBargained { skip } => op!(IfBargained, skip: skip),
        CreateTokens {
            token,
            amount,
            tapped,
        } => op!(CreateTokens, token: token.identity(), amount: amount, tapped: tapped),
        Draw(players, amount) => op!(Draw, players: name(players), amount: amount),
        GainLife(players, amount) => op!(GainLife, players: name(players), amount: amount),
        _ => {
            // Preserve the pinned enum discriminant for coverage diagnostics. Fields on other
            // instructions are unavailable to adjudication until a typed export is added.
            let details = name(step);
            let opcode = details.split([' ', '(', '{']).next().unwrap();
            json!({ "op": opcode, "details": details })
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = env::args_os().nth(1).ok_or("expected output file path")?;
    let catalogue = catalogue();
    let mut cards = serde_json::Map::new();
    for card in Card::catalogue().filter(|card| card.is_supported()) {
        let definition = &catalogue.definitions[card.index()];
        let (plain, modes) = match definition.effect {
            Effect::Spell(targets, program) => (branch(targets, program), Vec::new()),
            Effect::Modal(modes) => (
                Value::Null,
                modes
                    .iter()
                    .map(|mode| branch(mode.targets, mode.program))
                    .collect(),
            ),
            _ => continue,
        };
        let reflexives = definition
            .triggers
            .iter()
            .enumerate()
            .filter(|(_, trigger)| matches!(trigger.condition, TriggerCondition::Reflexive))
            .map(|(slot, trigger)| (slot.to_string(), branch(trigger.targets, trigger.program)))
            .collect::<serde_json::Map<_, _>>();
        let extras = catalogue.rules[card.index()].extras;
        let card_info = card.info();
        let row = json!({
            "name": card.name(),
            "oracle_id": card_info.oracle_id,
            "type_line": card_info.type_line,
            "standard_legal": card_info.standard_legal,
            "plain": plain, "modes": modes, "reflexives": reflexives,
            "has_gift": extras.gift.is_some(),
            "has_additional_cost": extras.additional_cost.is_some(),
        });
        if cards.insert(card.identity().to_owned(), row).is_some() {
            return Err(format!("duplicate spell identity {}", card.identity()).into());
        }
    }
    let mut output = BufWriter::new(File::create(output)?);
    serde_json::to_writer(
        &mut output,
        &json!({ "catalogue_version": CATALOGUE_VERSION, "cards": cards }),
    )?;
    use std::io::Write;
    output.flush()?;
    Ok(())
}
