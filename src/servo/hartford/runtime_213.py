"""Explicit latest-main runtime projection into frozen Hartford semantic features."""
RUNTIME_REVISION = "0ddbc78533db881eee69004ee319aa409a84c2df"
RUNTIME_SCHEMA = 213
NEW_FIELDS = {'ChooseMeldOrder': ('first',),
 'FinishAdditionalCostGroup': (),
 'ChooseResolvedDamageReplacement': ('effect',),
 'ChooseResolvedCounterReplacement': ('effect',),
 'ChooseDamageSource': ('source',),
 'ChooseStackDamageSource': ('id',),
 'ChooseCopiedSagaLore': ('object', 'amount'),
 'BeginDelve': (),
 'BeginCreatureTapPayment': (),
 'ChooseDelver': ('object',),
 'ChooseCreatureTapPayment': ('object',),
 'ChooseEntryAttackingDefender': ('defender',),
 'ChooseLibraryCastPermission': ('with_counter',),
 'ChooseSourceCounterKind': ('counter',),
 'ChooseResolutionColor': ('color',),
 'ChoosePermanentType': ('permanent_type',),
 'ChoosePowerThreshold': ('value',),
 'ChooseEffectObject': ('object',),
 'FinishEffectChoice': (),
 'ChooseColorCounter': ('object',),
 'FinishHandSelection': (),
 'BottomHandCard': ('object',),
 'Blight': ('object',),
 'PaySneakReturn': ('object',),
 'PayWebSlingingReturn': ('object',),
 'AnnounceGraveyardAdditionalCosts': ('card',),
 'AnnounceGraveyardFinality': ('card', 'sneak'),
 'AnnounceGraveyardPaid': ('object', 'permission', 'face', 'method', 'flash_surcharge'),
 'AnnounceGraveyardWithLife': ('object', 'face', 'method', 'flash_surcharge', 'life', 'entry_counter'),
 'AnnounceSelfGraveyardWithCounter': ('object', 'method', 'flash_surcharge'),
 'AnnounceArtifactFood': ('source', 'grantor', 'ability'),
 'AnnounceCreatureGrant': ('source', 'grantor', 'ability'),
 'AnnounceRetainedCopyAbility': ('source',),
 'AnnounceEmbalm': ('source', 'acquisition'),
 'AnnounceSelfGrantedMana': ('source', 'grant_timestamp', 'counter_payment', 'production'),
 'ChooseConspire': ('pay',),
 'ChooseBeholdType': ('creature_type',),
 'PayConspire': ('objects',),
 'ChooseWaterbendCost': ('pay',),
 'ChooseSharedCreature': ('object',),
 'ChooseEntryBatchCopy': ('object',),
 'ChooseCounterRemoval': ('counters',),
 'ChoosePowerDifferenceCreature': ('object',),
 'ChooseEntryCopy': ('object',),
 'ChooseEntryExile': ('object',),
 'FinishEntryExile': (),
 'ChooseEntryDevour': ('object',),
 'FinishEntryDevour': (),
 'ChooseEntryRiot': ('counter',),
 'ChooseAuraPlayerAttachment': ('player',),
 'CastFreeDuringResolution': ('object', 'face'),
 'AnnounceLinkedFree': ('card', 'source', 'face', 'flash_surcharge'),
 'AnnounceLinkedPaid': ('object', 'source', 'face', 'flash_surcharge'),
 'AnnounceLinkedWaterbend': ('object', 'source', 'face', 'flash_surcharge'),
 'AnnounceLinkedExileCounterCost': ('card', 'source', 'face', 'flash_surcharge'),
 'AnnounceGrantedMana': ('card', 'grantor', 'production'),
 'AnnounceGrantedManaTemplate': ('source', 'grantor', 'ability', 'production'),
 'ChooseCastBehold': ('pay',),
 'ChooseBeholdCost': ('object',),
 'AnnounceGraveyardBack': ('card', 'permission', 'permanent_type'),
 'AnnounceGraveyardRoom': ('card', 'door', 'flash_surcharge', 'permission', 'permanent_type'),
 'AnnounceFreeGraveyardAdditionalCosts': ('card', 'face', 'flash_surcharge'),
 'AnnounceGrantedZeroFlashback': ('card', 'flash_surcharge'),
 'AnnounceGrantedFixedFlashback': ('card', 'cost', 'flash_surcharge'),
 'ChooseResolutionCost': ('index',),
 'AnnounceTaxedExile': ('object', 'face', 'method', 'flash_surcharge', 'surcharge'),
 'PlayTaxedExileLand': ('object',),
 'AnnounceExileForZero': ('object', 'provider', 'face', 'flash_surcharge', 'origin'),
 'AnnounceCastWithManaAlternative': ('object', 'provider', 'face', 'cost', 'flash_surcharge', 'origin'),
 'AnnounceCastWithEvidenceAlternative': ('object',
                                         'provider',
                                         'face',
                                         'threshold',
                                         'flash_surcharge',
                                         'origin'),
 'AnnounceLibraryLife': ('card', 'face', 'flash_surcharge'),
 'AnnounceLibraryTop': ('object', 'face', 'method', 'flash_surcharge', 'permission'),
 'AnnounceGraveyardFlashSurcharge': ('card',),
 'AnnounceGrantedWarp': ('card', 'face', 'flash_surcharge', 'cost'),
 'AnnounceLinkedAlternative': ('object', 'source', 'method'),
 'AnnounceWebSlinging': ('card', 'face', 'cost', 'flash_surcharge', 'origin'),
 'AnnounceRoom': ('card', 'door', 'flash_surcharge'),
 'AnnounceSplit': ('card', 'half', 'method', 'flash_surcharge'),
 'BeginRoomUnlock': ('object', 'door', 'cost'),
 'PayRoomUnlock': ('payment',),
 'AbortRoomUnlock': (),
 'ChooseRoomDoor': ('object', 'door', 'change'),
 'AnnounceForetell': ('object',),
 'PayForetell': ('payment',),
 'AnnounceForetold': ('object', 'face', 'flash_surcharge'),
 'AnnounceLibraryTopPlot': ('object', 'cost', 'x_symbols'),
 'BeginFaceUpX': ('object', 'cost', 'x_symbols'),
 'AnnouncePlottedFace': ('card', 'face'),
 'AnnounceGrantedHarmonize': ('card', 'face'),
 'AnnounceGrantedMayhem': ('card', 'face', 'flash_surcharge'),
 'AnnounceInheritedAbility': ('source', 'slot', 'counter_payment'),
 'AnnounceInheritedMana': ('source', 'slot', 'counter_payment', 'production'),
 'ActivateInheritedMana': ('source', 'slot', 'counter_payment', 'payment', 'production'),
 'CancelBlockDeclaration': (),
 'PayBlockCost': ('payment',),
 'AbortBlockPayment': (),
 'ChooseLegendarySearchZones': ('library', 'outside'),
 'ChooseLegendaryFound': ('index',),
 'ChooseGraveyardHandLibrarySearchZones': ('graveyard', 'hand', 'library'),
 'ChooseSearchGraveyard': ('card',),
 'ChooseEquipmentRecipient': ('recipient',),
 'ChooseLinkedCreature': ('object',)}
NEW_DECISIONS = ('behold_cost', 'behold_type', 'block_payment', 'card_name', 'cast_behold', 'conspire', 'conspire_payment', 'copied_saga_lore', 'creature_tap_payment', 'damage_source', 'delve', 'entry_attacking_defender', 'entry_batch_copy', 'entry_choice', 'entry_copy', 'entry_devour', 'entry_exile', 'entry_riot', 'foretell_payment', 'legendary_split_search', 'library_cast_permission', 'life_gain_replacement', 'meld_ordering', 'plot_x', 'power_threshold', 'resolution_color', 'resolution_permanent_type', 'room_choice', 'room_unlock_payment', 'sneak_return_cost', 'source_counter_kind', 'untap_step_choice', 'waterbend_cost', 'web_slinging_return_cost')


def project_action(action):
    """Preserve common action roles; added runtime kind gets its own input flag.

    The original response remains the engine response. This function only
    projects policy features and never alters which legal action is executed.
    """
    from ..neural.standard_features import FIELDS
    kind=action['kind']
    if kind in FIELDS:
        return action, {}
    if kind not in NEW_FIELDS or set(action)-{'kind'} != set(NEW_FIELDS[kind]):
        raise ValueError('Unsupported schema-213 action fields: '+repr(action))
    extra={'runtime.'+kind:True}
    def card(ref):
        return ref.get('card',ref.get('id')) if isinstance(ref,dict) else ref
    obj=action.get('object',action.get('source',action.get('first',action.get('recipient'))))
    source=card(action.get('card',obj))
    if 'payment' in action:
        return dict(kind='PayCosts',payment=action['payment']),extra
    if 'production' in action:
        return dict(kind='AnnounceMana',card=source,ability=action.get('ability',action.get('slot')),
                    counter_payment=action.get('counter_payment',{}),production=action['production']),extra
    if kind.startswith('Announce') or kind in ('CastFreeDuringResolution','BeginRoomUnlock','BeginFaceUpX'):
        if 'ability' in action or 'slot' in action or kind in ('AnnounceRetainedCopyAbility','AnnounceEmbalm'):
            return dict(kind='AnnounceActivate',card=source,ability=action.get('ability',action.get('slot')),
                        counter_payment=action.get('counter_payment',{})),extra
        return dict(kind='AnnounceCast',card=source),extra
    if kind=='PlayTaxedExileLand':return dict(kind='PlayLand',card=source),extra
    if kind=='BottomHandCard':return dict(kind='Bottom',card=source),extra
    if kind=='ChooseCopiedSagaLore':
        return dict(kind='AssignDamage',target={'Card':source},amount=action['amount']),extra
    if 'defender' in action:return dict(kind='ChooseHandDefender',defender=action['defender']),extra
    if kind=='ChooseAuraPlayerAttachment':return dict(kind='ChooseTarget',target={'Player':action['player']}),extra
    if kind=='ChooseStackDamageSource':return dict(kind='ChooseTarget',target={'Stack':action['id']}),extra
    if kind=='ChooseSearchGraveyard':return dict(kind='ChooseSearch',card=action['card']),extra
    if obj is not None:return dict(kind='ChooseHandCard',object={'card':card(obj)}),extra
    if 'pay' in action:return dict(kind='ChooseOptional',accept=action['pay']),extra
    if 'with_counter' in action:return dict(kind='ChooseOptional',accept=action['with_counter']),extra
    if 'value' in action:return dict(kind='ChooseX',value=action['value']),extra
    if 'index' in action:return dict(kind='ChooseMode',mode=action['index']),extra
    if 'effect' in action:return dict(kind='ChooseMode',mode=None),extra
    if 'creature_type' in action:return dict(kind='ChooseCreatureType',creature_type=action['creature_type']),extra
    if kind=='ChooseSourceCounterKind':return dict(kind='SelectTargetCounter',counter=action['counter']),extra
    if kind=='ChooseResolutionColor':
        names=('White','Blue','Black','Red','Green','Colorless')
        return dict(kind='ChooseMana',production=[int(action['color']==n) for n in names]),extra
    if kind=='ChoosePermanentType':
        names=('Creature','Artifact','Enchantment','Planeswalker','Land','Battle')
        return dict(kind='ChooseMode',mode=names.index(action['permanent_type'])),extra
    if 'library' in action:
        return dict(kind='ChooseSearchZones',library=action['library'],graveyard=action.get('graveyard',False)),extra
    if kind=='ChooseEntryRiot':return dict(kind='ChooseOptional',accept=action['counter']),extra
    if kind=='CancelBlockDeclaration':return dict(kind='FinishBlockers'),dict(extra,undo=True)
    if kind.startswith(('Finish','Abort','Begin')) or kind in ('PayConspire','ChooseCounterRemoval'):
        return dict(kind='FinishLibrarySelection'),extra
    raise ValueError('Missing explicit schema-213 projection: '+repr(action))
