"""Test suite for the post-conversation analysis API and analyzers.

Run with: python manage.py test
"""
import csv
import io
import json
from datetime import datetime, timedelta, timezone as dt_timezone

from django.test import TestCase
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APIClient

from .analyzers import (
    analyze_conversation,
    get_ai_messages,
    get_user_messages,
)
from .models import Conversation, ConversationAnalysis, Message
from .tasks import analyze_all_pending_conversations, analyze_conversation_task

EXPECTED_KEYS = {
    'clarity_score', 'relevance_score', 'accuracy_score', 'completeness_score',
    'sentiment', 'sentiment_score', 'empathy_score', 'avg_response_time',
    'resolution', 'fallback_count', 'overall_score', 'escalation_needed',
}

HAPPY_PATH = [
    {'sender': 'user', 'message': 'Hi, my order has not arrived and I am really upset. Where is it?'},
    {'sender': 'ai', 'message': 'I am sorry to hear that. I understand how frustrating this is. Can you share your order ID so I can track it?'},
    {'sender': 'user', 'message': 'It is 12345.'},
    {'sender': 'ai', 'message': 'Thanks! Your order 12345 was shipped yesterday and will arrive tomorrow.'},
    {'sender': 'user', 'message': 'Great, thank you so much!'},
]

FALLBACK_LOOP = [
    {'sender': 'user', 'message': 'This is terrible, nothing works and I am furious. Why was I charged twice?'},
    {'sender': 'ai', 'message': "I don't understand. Could you rephrase that?"},
    {'sender': 'user', 'message': 'I was charged twice for the same order! Fix it now.'},
    {'sender': 'ai', 'message': "I'm not sure I can help with that. Please try again later."},
    {'sender': 'user', 'message': 'This is the worst support ever.'},
    {'sender': 'ai', 'message': "I don't know the answer. Could you rephrase?"},
]


class AnalyzerContractTests(TestCase):
    def test_result_has_all_model_keys(self):
        result = analyze_conversation(HAPPY_PATH)
        self.assertEqual(set(result.keys()), EXPECTED_KEYS)

    def test_scores_stay_in_valid_ranges(self):
        for conversation in (HAPPY_PATH, FALLBACK_LOOP, [], [{'sender': 'user', 'message': 'hello'}]):
            result = analyze_conversation(conversation)
            for key in ('clarity_score', 'relevance_score', 'accuracy_score',
                        'completeness_score', 'empathy_score', 'overall_score'):
                self.assertGreaterEqual(result[key], 0.0, key)
                self.assertLessEqual(result[key], 1.0, key)
            self.assertGreaterEqual(result['sentiment_score'], -1.0)
            self.assertLessEqual(result['sentiment_score'], 1.0)
            self.assertIn(result['sentiment'], ('positive', 'neutral', 'negative'))
            self.assertGreaterEqual(result['fallback_count'], 0)

    def test_empty_input_is_safe_and_neutral(self):
        result = analyze_conversation([])
        self.assertEqual(result['sentiment'], 'neutral')
        self.assertFalse(result['resolution'])
        self.assertFalse(result['escalation_needed'])


class AnalyzerBehaviorTests(TestCase):
    def test_resolved_conversation_scores_positive(self):
        result = analyze_conversation(HAPPY_PATH)
        self.assertEqual(result['sentiment'], 'positive')
        self.assertGreater(result['sentiment_score'], 0.1)
        self.assertTrue(result['resolution'])
        self.assertEqual(result['fallback_count'], 0)
        self.assertFalse(result['escalation_needed'])
        self.assertGreater(result['overall_score'], 0.6)

    def test_fallback_loop_flags_escalation(self):
        result = analyze_conversation(FALLBACK_LOOP)
        self.assertEqual(result['fallback_count'], 3)
        self.assertEqual(result['sentiment'], 'negative')
        self.assertFalse(result['resolution'])
        self.assertTrue(result['escalation_needed'])

    def test_empathy_detected_for_upset_user(self):
        result = analyze_conversation(HAPPY_PATH)
        # AI apologized and acknowledged frustration.
        self.assertGreaterEqual(result['empathy_score'], 0.6)

    def test_response_time_from_iso_timestamps(self):
        messages = [
            {'sender': 'user', 'message': 'Where is my refund?',
             'timestamp': '2026-01-01T10:00:00+00:00'},
            {'sender': 'ai', 'message': 'Your refund was processed today.',
             'timestamp': '2026-01-01T10:00:30+00:00'},
        ]
        result = analyze_conversation(messages)
        self.assertEqual(result['avg_response_time'], 30.0)

    def test_message_split_helpers(self):
        self.assertEqual(len(get_ai_messages(HAPPY_PATH)), 2)
        self.assertEqual(len(get_user_messages(HAPPY_PATH)), 3)


class AnalyzerEdgeCaseTests(TestCase):
    """Regression tests for timestamp mixing and question detection."""

    def test_mixed_naive_and_aware_timestamps_do_not_crash(self):
        messages = [
            {'sender': 'user', 'message': 'Hi there', 'timestamp': '2024-01-01T10:00:00Z'},
            {'sender': 'ai', 'message': 'Hello, how can I help?', 'timestamp': '2024-01-01T10:00:05'},
        ]
        result = analyze_conversation(messages)
        self.assertEqual(result['avg_response_time'], 5.0)

    def test_offset_timestamps_are_compared_in_absolute_time(self):
        messages = [
            {'sender': 'user', 'message': 'Hi', 'timestamp': '2024-01-01T10:00:00+00:00'},
            {'sender': 'ai', 'message': 'Hello', 'timestamp': '2024-01-01T15:30:10+05:30'},
        ]
        self.assertEqual(analyze_conversation(messages)['avg_response_time'], 10.0)

    def test_statement_containing_question_word_is_not_a_question(self):
        # "shows" contains "how"; it is a statement, not an unanswered question.
        messages = [
            {'sender': 'user', 'message': 'That shows it, thanks'},
            {'sender': 'ai', 'message': 'ok'},
        ]
        self.assertEqual(analyze_conversation(messages)['completeness_score'], 0.8)

    def test_real_question_without_question_mark_still_counts(self):
        messages = [
            {'sender': 'user', 'message': 'how do I reset my password'},
            {'sender': 'ai', 'message': 'Open settings and choose reset password.'},
        ]
        self.assertEqual(analyze_conversation(messages)['completeness_score'], 1.0)

    def test_question_mark_mid_message_counts_as_question(self):
        messages = [
            {'sender': 'user', 'message': 'Is it open? Thanks'},
            {'sender': 'ai', 'message': 'ok'},
        ]
        self.assertEqual(analyze_conversation(messages)['completeness_score'], 0.0)


class ConversationApiTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.payload = {
            'title': 'Order inquiry',
            'messages': [
                {'sender': 'user', 'message': 'Where is my order?'},
                {'sender': 'ai', 'message': 'Your order 12345 was shipped yesterday and arrives tomorrow.'},
                {'sender': 'user', 'message': 'Perfect, thanks!'},
            ],
        }

    def _create_conversation(self):
        response = self.client.post('/api/conversations/', self.payload, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        return response.data['id']

    def test_create_conversation_with_messages(self):
        conversation_id = self._create_conversation()
        conversation = Conversation.objects.get(id=conversation_id)
        self.assertEqual(conversation.messages.count(), 3)
        self.assertFalse(conversation.is_analyzed)

    def test_create_conversation_requires_messages(self):
        response = self.client.post('/api/conversations/', {'title': 'Empty'}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_analyze_endpoint_creates_analysis(self):
        conversation_id = self._create_conversation()
        response = self.client.post('/api/analyse/', {'conversation_id': conversation_id}, format='json')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('analysis', response.data)
        conversation = Conversation.objects.get(id=conversation_id)
        self.assertTrue(conversation.is_analyzed)
        analysis = ConversationAnalysis.objects.get(conversation=conversation)
        self.assertGreaterEqual(analysis.overall_score, 0.0)
        self.assertLessEqual(analysis.overall_score, 1.0)

    def test_analyze_endpoint_is_idempotent(self):
        conversation_id = self._create_conversation()
        for _ in range(2):
            response = self.client.post('/api/analyse/', {'conversation_id': conversation_id}, format='json')
            self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(ConversationAnalysis.objects.count(), 1)

    def test_analyze_rejects_unknown_conversation(self):
        response = self.client.post('/api/analyse/', {'conversation_id': 9999}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_reports_endpoint_lists_analyses(self):
        conversation_id = self._create_conversation()
        self.client.post('/api/analyse/', {'conversation_id': conversation_id}, format='json')
        response = self.client.get('/api/reports/')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        results = response.data.get('results', response.data)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['conversation_title'], 'Order inquiry')

    def test_reports_filter_by_sentiment(self):
        conversation_id = self._create_conversation()
        self.client.post('/api/analyse/', {'conversation_id': conversation_id}, format='json')
        response = self.client.get('/api/reports/?sentiment=negative')
        results = response.data.get('results', response.data)
        self.assertEqual(len(results), 0)
        response = self.client.get('/api/reports/?sentiment=positive')
        results = response.data.get('results', response.data)
        self.assertEqual(len(results), 1)


class TypographicApostropheTests(TestCase):
    def conversation(self, apostrophe):
        return [
            {'sender': 'user', 'message': 'My order is late and I am upset'},
            {'sender': 'ai', 'message': (
                f"I{apostrophe}m sorry to hear that. I{apostrophe}m not sure what happened, "
                f"I don{apostrophe}t know.")},
        ]

    def test_curly_apostrophes_score_like_straight_ones(self):
        self.assertEqual(
            analyze_conversation(self.conversation('\u2019')),
            analyze_conversation(self.conversation("'")),
        )

    def test_curly_apostrophe_fallback_and_empathy_detected(self):
        result = analyze_conversation(self.conversation('\u2019'))
        self.assertEqual(result['fallback_count'], 1)
        self.assertEqual(result['empathy_score'], 1.0)

    def test_input_messages_are_not_modified(self):
        messages = self.conversation('\u2019')
        analyze_conversation(messages)
        self.assertIn('\u2019', messages[1]['message'])


class EmptyConversationTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_create_rejects_empty_message_list(self):
        response = self.client.post(
            '/api/conversations/', {'title': 'Empty', 'messages': []}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('messages', response.data)
        self.assertEqual(Conversation.objects.count(), 0)

    def test_analyse_rejects_conversation_without_messages(self):
        conversation = Conversation.objects.create(title='No messages')
        response = self.client.post(
            '/api/analyse/', {'conversation_id': conversation.id}, format='json')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(ConversationAnalysis.objects.count(), 0)
        conversation.refresh_from_db()
        self.assertFalse(conversation.is_analyzed)

    def test_task_reports_error_and_leaves_conversation_pending(self):
        conversation = Conversation.objects.create(title='No messages')
        result = analyze_conversation_task(conversation.id)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(ConversationAnalysis.objects.count(), 0)
        conversation.refresh_from_db()
        self.assertFalse(conversation.is_analyzed)


class ReportFilterTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        upset = [
            {'sender': 'user', 'message': 'This is terrible and awful, where is my refund?'},
            {'sender': 'ai', 'message': "I don't know, try again later"},
            {'sender': 'user', 'message': 'You are useless?'},
            {'sender': 'ai', 'message': "I can't help with that."},
            {'sender': 'ai', 'message': 'Unable to help.'},
        ]
        happy = [
            {'sender': 'user', 'message': 'Thanks, great service'},
            {'sender': 'ai', 'message': 'You are welcome, happy to help today.'},
        ]
        for messages in (upset, happy):
            created = self.client.post(
                '/api/conversations/', {'title': 't', 'messages': messages}, format='json')
            self.client.post('/api/analyse/', {'conversation_id': created.data['id']}, format='json')

    def _flags(self, query, field):
        response = self.client.get('/api/reports/' + query)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        return [row[field] for row in response.data['results']]

    def test_fixture_has_one_escalated_and_one_not(self):
        self.assertEqual(sorted(self._flags('', 'escalation_needed')), [False, True])

    def test_escalation_filter_is_applied(self):
        self.assertEqual(self._flags('?escalation_needed=true', 'escalation_needed'), [True])
        self.assertEqual(self._flags('?escalation_needed=false', 'escalation_needed'), [False])

    def test_resolution_accepts_one_and_zero(self):
        self.assertEqual(self._flags('?resolution=1', 'resolution'), [True])
        self.assertEqual(self._flags('?resolution=0', 'resolution'), [False])

    def test_boolean_filters_are_case_insensitive(self):
        self.assertEqual(self._flags('?resolution=TRUE', 'resolution'), [True])

    def test_unrecognized_boolean_value_is_a_bad_request(self):
        for query in ('?resolution=banana', '?escalation_needed=maybe'):
            self.assertEqual(self.client.get('/api/reports/' + query).status_code,
                             status.HTTP_400_BAD_REQUEST)

    def test_filters_combine(self):
        self.assertEqual(
            self._flags('?escalation_needed=true&resolution=true', 'resolution'), [])


class ReportScoreFilterTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        upset = [
            {'sender': 'user', 'message': 'This is terrible and awful, where is my refund?'},
            {'sender': 'ai', 'message': "I don't know, try again later"},
            {'sender': 'user', 'message': 'You are useless?'},
            {'sender': 'ai', 'message': "I can't help with that."},
            {'sender': 'ai', 'message': 'Unable to help.'},
        ]
        happy = [
            {'sender': 'user', 'message': 'Thanks, great service'},
            {'sender': 'ai', 'message': 'You are welcome, happy to help today.'},
        ]
        for messages in (upset, happy):
            created = self.client.post(
                '/api/conversations/', {'title': 't', 'messages': messages}, format='json')
            self.client.post('/api/analyse/', {'conversation_id': created.data['id']}, format='json')
        # Ordered highest-first by the endpoint's default ordering.
        self.high, self.low = [
            row['overall_score'] for row in self.client.get('/api/reports/').data['results']]
        self.assertGreater(self.high, self.low)

    def _scores(self, query):
        response = self.client.get('/api/reports/' + query)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        return [row['overall_score'] for row in response.data['results']]

    def test_min_score_keeps_only_high_scorers(self):
        self.assertEqual(self._scores(f'?min_score={self.high}'), [self.high])

    def test_max_score_keeps_only_low_scorers(self):
        self.assertEqual(self._scores(f'?max_score={self.low}'), [self.low])

    def test_band_boundaries_are_inclusive(self):
        self.assertEqual(
            self._scores(f'?min_score={self.low}&max_score={self.low}'), [self.low])

    def test_full_band_returns_everything(self):
        self.assertEqual(self._scores('?min_score=0&max_score=1'), [self.high, self.low])

    def test_inverted_band_is_a_bad_request(self):
        response = self.client.get('/api/reports/?min_score=0.9&max_score=0.1')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_non_numeric_and_out_of_range_values_are_bad_requests(self):
        for query in ('?min_score=banana', '?max_score=2', '?min_score=-0.5'):
            self.assertEqual(self.client.get('/api/reports/' + query).status_code,
                             status.HTTP_400_BAD_REQUEST)

    def test_summary_respects_score_band(self):
        data = self.client.get(f'/api/reports/summary/?min_score={self.high}').data
        self.assertEqual(data['total_analyses'], 1)
        self.assertAlmostEqual(data['average_overall_score'], round(self.high, 3))


class ReportSummaryTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        upset = [
            {'sender': 'user', 'message': 'This is terrible and awful, where is my refund?'},
            {'sender': 'ai', 'message': "I don't know, try again later"},
            {'sender': 'user', 'message': 'You are useless?'},
            {'sender': 'ai', 'message': "I can't help with that."},
            {'sender': 'ai', 'message': 'Unable to help.'},
        ]
        happy = [
            {'sender': 'user', 'message': 'Thanks, great service'},
            {'sender': 'ai', 'message': 'You are welcome, happy to help today.'},
        ]
        for messages in (upset, happy):
            created = self.client.post(
                '/api/conversations/', {'title': 't', 'messages': messages}, format='json')
            self.client.post('/api/analyse/', {'conversation_id': created.data['id']}, format='json')

    def test_summary_aggregates_all_analyses(self):
        response = self.client.get('/api/reports/summary/')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = response.data
        self.assertEqual(data['total_analyses'], 2)
        self.assertEqual(data['resolved'], 1)
        self.assertEqual(data['resolution_rate'], 0.5)
        self.assertEqual(data['escalations'], 1)
        self.assertEqual(data['by_sentiment'], {'positive': 1, 'neutral': 0, 'negative': 1})
        from django.db.models import Avg
        expected = ConversationAnalysis.objects.aggregate(a=Avg('overall_score'))['a']
        self.assertAlmostEqual(data['average_overall_score'], round(expected, 3))
        self.assertIsNotNone(data['average_response_time'])
        self.assertIsNotNone(data['average_fallback_count'])

    def test_summary_respects_filters(self):
        data = self.client.get('/api/reports/summary/?sentiment=negative').data
        self.assertEqual(data['total_analyses'], 1)
        self.assertEqual(data['escalations'], 1)
        self.assertEqual(data['resolved'], 0)
        self.assertEqual(data['resolution_rate'], 0.0)
        self.assertEqual(data['by_sentiment'], {'positive': 0, 'neutral': 0, 'negative': 1})
        data = self.client.get('/api/reports/summary/?resolution=true').data
        self.assertEqual(data['total_analyses'], 1)
        self.assertEqual(data['resolution_rate'], 1.0)

    def test_summary_reports_per_metric_averages(self):
        data = self.client.get('/api/reports/summary/').data
        self.assertEqual(set(data['average_scores']),
                         {'clarity', 'relevance', 'accuracy', 'completeness',
                          'empathy', 'sentiment'})
        from django.db.models import Avg
        for key in data['average_scores']:
            expected = ConversationAnalysis.objects.aggregate(
                a=Avg(f'{key}_score'))['a']
            self.assertAlmostEqual(data['average_scores'][key], round(expected, 3))

    def test_summary_metric_averages_respect_filters(self):
        data = self.client.get('/api/reports/summary/?sentiment=negative').data
        negative = ConversationAnalysis.objects.get(sentiment='negative')
        for key in data['average_scores']:
            # A single-row filter means each average is that row's own score.
            self.assertAlmostEqual(
                data['average_scores'][key],
                round(getattr(negative, f'{key}_score'), 3))

    def test_summary_metric_averages_are_none_on_empty(self):
        ConversationAnalysis.objects.all().delete()
        data = self.client.get('/api/reports/summary/').data
        self.assertEqual(data['average_scores'],
                         {key: None for key in
                          ('clarity', 'relevance', 'accuracy', 'completeness',
                           'empathy', 'sentiment')})

    def _make_analysis(self, overall, sentiment='neutral'):
        conversation = Conversation.objects.create(title=f'score {overall}')
        return ConversationAnalysis.objects.create(
            conversation=conversation,
            clarity_score=0.5, relevance_score=0.5, accuracy_score=0.5,
            completeness_score=0.5, sentiment=sentiment, sentiment_score=0.0,
            empathy_score=0.5, avg_response_time=1.0, resolution=True,
            escalation_needed=False, fallback_count=0, overall_score=overall)

    def test_summary_score_distribution_bands(self):
        ConversationAnalysis.objects.all().delete()
        for score in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
            self._make_analysis(score)
        data = self.client.get('/api/reports/summary/').data
        # Bands are lower-inclusive and upper-exclusive; the top band is
        # closed so a perfect 1.0 counts.
        self.assertEqual(data['score_distribution'], {
            '0-0.25': 2, '0.25-0.5': 2, '0.5-0.75': 2, '0.75-1': 3})
        self.assertEqual(sum(data['score_distribution'].values()),
                         data['total_analyses'])

    def test_summary_score_distribution_respects_filters(self):
        ConversationAnalysis.objects.all().delete()
        self._make_analysis(0.1, sentiment='negative')
        self._make_analysis(0.9, sentiment='positive')
        self._make_analysis(0.95, sentiment='positive')
        data = self.client.get('/api/reports/summary/?sentiment=positive').data
        self.assertEqual(data['score_distribution'], {
            '0-0.25': 0, '0.25-0.5': 0, '0.5-0.75': 0, '0.75-1': 2})

    def test_summary_score_distribution_zero_filled_on_empty(self):
        ConversationAnalysis.objects.all().delete()
        data = self.client.get('/api/reports/summary/').data
        self.assertEqual(data['score_distribution'], {
            '0-0.25': 0, '0.25-0.5': 0, '0.5-0.75': 0, '0.75-1': 0})

    def test_summary_on_empty_store_is_zero_filled(self):
        ConversationAnalysis.objects.all().delete()
        data = self.client.get('/api/reports/summary/').data
        self.assertEqual(data['total_analyses'], 0)
        self.assertEqual(data['resolved'], 0)
        self.assertIsNone(data['resolution_rate'])
        self.assertEqual(data['escalations'], 0)
        self.assertIsNone(data['average_overall_score'])
        self.assertIsNone(data['average_response_time'])
        self.assertEqual(data['by_sentiment'], {'positive': 0, 'neutral': 0, 'negative': 0})


class CeleryTaskTests(TestCase):
    def _conversation(self, analyzed=False):
        conversation = Conversation.objects.create(title='Refund request')
        Message.objects.create(conversation=conversation, sender='user',
                               text='I want a refund for order 12345, this is unacceptable.')
        Message.objects.create(conversation=conversation, sender='ai',
                               text='I am sorry about that. I have issued a full refund for order 12345 today.')
        conversation.is_analyzed = analyzed
        conversation.save()
        return conversation

    def test_analyze_conversation_task(self):
        conversation = self._conversation()
        result = analyze_conversation_task(conversation.id)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['conversation_id'], conversation.id)
        conversation.refresh_from_db()
        self.assertTrue(conversation.is_analyzed)
        self.assertTrue(ConversationAnalysis.objects.filter(conversation=conversation).exists())

    def test_analyze_conversation_task_handles_missing_id(self):
        result = analyze_conversation_task(9999)
        self.assertEqual(result['status'], 'error')

    def test_analyze_all_pending_conversations(self):
        pending = self._conversation(analyzed=False)
        done = self._conversation(analyzed=True)
        analyze_all_pending_conversations()
        pending.refresh_from_db()
        done.refresh_from_db()
        self.assertTrue(pending.is_analyzed)
        # Already-analyzed conversation is not reprocessed.
        self.assertFalse(ConversationAnalysis.objects.filter(conversation=done).exists())


TIMED_PAYLOAD = {
    'title': 'Timed inquiry',
    'messages': [
        {'sender': 'user', 'message': 'Where is my refund?',
         'timestamp': '2026-01-01T10:00:00Z'},
        {'sender': 'ai', 'message': 'Your refund was processed today.',
         'timestamp': '2026-01-01T10:00:30Z'},
    ],
}


class TimestampImportTests(TestCase):
    """Imported conversations keep their real timestamps end to end."""

    def setUp(self):
        self.client = APIClient()

    def test_api_import_preserves_message_timestamps(self):
        response = self.client.post('/api/conversations/', TIMED_PAYLOAD, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        conversation = Conversation.objects.get(id=response.data['id'])
        timestamps = [m.timestamp.isoformat() for m in conversation.messages.all()]
        self.assertEqual(
            timestamps,
            ['2026-01-01T10:00:00+00:00', '2026-01-01T10:00:30+00:00'],
        )

    def test_messages_without_timestamps_still_get_one(self):
        payload = {
            'title': 'Untimed',
            'messages': [
                {'sender': 'user', 'message': 'Hi'},
                {'sender': 'ai', 'message': 'Hello, how can I help?'},
            ],
        }
        response = self.client.post('/api/conversations/', payload, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        conversation = Conversation.objects.get(id=response.data['id'])
        for message in conversation.messages.all():
            self.assertIsNotNone(message.timestamp)

    def test_analyze_endpoint_uses_stored_timestamps(self):
        response = self.client.post('/api/conversations/', TIMED_PAYLOAD, format='json')
        conversation_id = response.data['id']
        response = self.client.post('/api/analyse/', {'conversation_id': conversation_id}, format='json')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['analysis']['avg_response_time'], 30.0)

    def test_celery_task_uses_stored_timestamps(self):
        conversation = Conversation.objects.create(title='Timed task')
        Message.objects.create(
            conversation=conversation, sender='user', text='Where is my refund?',
            timestamp='2026-01-01T10:00:00+00:00',
        )
        Message.objects.create(
            conversation=conversation, sender='ai', text='Your refund was processed today.',
            timestamp='2026-01-01T10:00:45+00:00',
        )
        result = analyze_conversation_task(conversation.id)
        self.assertEqual(result['status'], 'success')
        analysis = ConversationAnalysis.objects.get(conversation=conversation)
        self.assertEqual(analysis.avg_response_time, 45.0)
class ReportExportTests(TestCase):
    """The export endpoint streams the filtered report set as CSV."""

    def setUp(self):
        self.client = APIClient()
        upset = [
            {'sender': 'user', 'message': 'This is terrible and awful, where is my refund?'},
            {'sender': 'ai', 'message': "I don't know, try again later"},
            {'sender': 'user', 'message': 'You are useless?'},
            {'sender': 'ai', 'message': "I can't help with that."},
            {'sender': 'ai', 'message': 'Unable to help.'},
        ]
        happy = [
            {'sender': 'user', 'message': 'Thanks, great service'},
            {'sender': 'ai', 'message': 'You are welcome, happy to help today.'},
        ]
        for messages in (upset, happy):
            created = self.client.post(
                '/api/conversations/', {'title': 't', 'messages': messages}, format='json')
            self.client.post('/api/analyse/', {'conversation_id': created.data['id']}, format='json')

    def _rows(self, query=''):
        response = self.client.get('/api/reports/export/' + query)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        rows = list(csv.reader(io.StringIO(response.content.decode('utf-8'))))
        return rows, response

    def test_export_is_a_csv_attachment(self):
        _, response = self._rows()
        self.assertEqual(response['Content-Type'], 'text/csv')
        self.assertIn('attachment', response['Content-Disposition'])
        self.assertIn('reports.csv', response['Content-Disposition'])

    def test_export_has_header_and_one_row_per_analysis(self):
        rows, _ = self._rows()
        self.assertEqual(len(rows), 3)
        header = rows[0]
        self.assertEqual(header[0], 'conversation_id')
        self.assertIn('overall_score', header)
        self.assertIn('sentiment', header)
        for data_row in rows[1:]:
            self.assertEqual(len(data_row), len(header))

    def test_export_row_values_match_the_analysis(self):
        rows, _ = self._rows()
        header = rows[0]
        record = dict(zip(header, rows[1]))
        analysis = ConversationAnalysis.objects.get(
            conversation_id=int(record['conversation_id']))
        self.assertEqual(float(record['overall_score']),
                         round(analysis.overall_score, 3))
        self.assertEqual(record['sentiment'], analysis.sentiment)
        self.assertEqual(record['conversation_title'], analysis.conversation.title)
        self.assertEqual(record['resolution'], str(analysis.resolution))

    def test_export_default_order_is_highest_score_first(self):
        rows, _ = self._rows()
        scores = [float(row[2]) for row in rows[1:]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_export_respects_sentiment_filter(self):
        rows, _ = self._rows('?sentiment=negative')
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][8], 'negative')

    def test_export_respects_score_band(self):
        rows, _ = self._rows('?min_score=0.9')
        self.assertLessEqual(len(rows), 3)
        for row in rows[1:]:
            self.assertGreaterEqual(float(row[2]), 0.9)

    def test_export_ignores_pagination(self):
        # PAGE_SIZE is 20; create enough extra analyses that a paginated
        # response would truncate the export.
        for i in range(21):
            conversation = Conversation.objects.create(title=f'bulk {i}')
            ConversationAnalysis.objects.create(
                conversation=conversation,
                clarity_score=0.5, relevance_score=0.5, accuracy_score=0.5,
                completeness_score=0.5, sentiment='neutral', sentiment_score=0.0,
                empathy_score=0.5, avg_response_time=5.0, resolution=True,
                escalation_needed=False, fallback_count=0, overall_score=0.5,
            )
        rows, _ = self._rows()
        self.assertEqual(len(rows), 1 + 23)

    def test_export_empty_set_returns_header_only(self):
        rows, _ = self._rows('?sentiment=positive&min_score=0.999')
        self.assertEqual(len(rows), 1)

    def test_export_rejects_unrecognized_boolean_filter(self):
        response = self.client.get('/api/reports/export/?resolution=maybe')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)


class ReportTrendTests(TestCase):
    """The /api/reports/trends/ per-day rollup."""

    def setUp(self):
        self.client = APIClient()

    def _make_analysis(self, score, resolution, when, sentiment='neutral'):
        conversation = Conversation.objects.create(title='t')
        analysis = ConversationAnalysis.objects.create(
            conversation=conversation,
            clarity_score=0.5, relevance_score=0.5, accuracy_score=0.5,
            completeness_score=0.5, sentiment=sentiment, sentiment_score=0.0,
            empathy_score=0.5, avg_response_time=5.0, resolution=resolution,
            escalation_needed=False, fallback_count=0, overall_score=score,
        )
        # auto_now_add stamps now() on create; override for time travel.
        ConversationAnalysis.objects.filter(id=analysis.id).update(created_at=when)
        return analysis

    def _daily(self, query=''):
        response = self.client.get('/api/reports/trends/' + query)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        return response.data

    def test_trends_empty_store_returns_no_days(self):
        data = self._daily()
        self.assertEqual(data['daily'], [])
        self.assertEqual(data['days'], 30)

    def test_trends_buckets_by_day(self):
        now = timezone.now()
        yesterday = now - timedelta(days=1)
        self._make_analysis(0.8, True, now)
        self._make_analysis(0.6, False, now)
        self._make_analysis(0.4, True, yesterday)
        daily = self._daily()['daily']
        self.assertEqual([row['date'] for row in daily],
                         [yesterday.date().isoformat(), now.date().isoformat()])
        first, second = daily
        self.assertEqual(first['analyses'], 1)
        self.assertAlmostEqual(first['average_overall_score'], 0.4)
        self.assertEqual(first['resolved'], 1)
        self.assertEqual(first['resolution_rate'], 1.0)
        self.assertEqual(second['analyses'], 2)
        self.assertAlmostEqual(second['average_overall_score'], 0.7)
        self.assertEqual(second['resolved'], 1)
        self.assertEqual(second['resolution_rate'], 0.5)

    def test_trends_days_window_excludes_older_analyses(self):
        now = timezone.now()
        self._make_analysis(0.9, True, now)
        self._make_analysis(0.1, False, now - timedelta(days=10))
        data = self._daily('?days=5')
        self.assertEqual(data['days'], 5)
        self.assertEqual(len(data['daily']), 1)
        self.assertAlmostEqual(data['daily'][0]['average_overall_score'], 0.9)
        self.assertEqual(len(self._daily()['daily']), 2)

    def test_trends_respects_filters(self):
        now = timezone.now()
        yesterday = now - timedelta(days=1)
        self._make_analysis(0.9, True, now, sentiment='negative')
        self._make_analysis(0.3, True, yesterday, sentiment='positive')
        daily = self._daily('?sentiment=positive')['daily']
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily[0]['date'], yesterday.date().isoformat())
        self.assertAlmostEqual(daily[0]['average_overall_score'], 0.3)

    def test_trends_rejects_bad_days_values(self):
        for query in ('?days=banana', '?days=0', '?days=-3', '?days=366'):
            response = self.client.get('/api/reports/trends/' + query)
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_trends_rejects_bad_filters_too(self):
        response = self.client.get('/api/reports/trends/?resolution=maybe')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)


class ReportDateFilterTests(TestCase):
    """The analyzed_after / analyzed_before window on the reports API."""

    def setUp(self):
        self.client = APIClient()

    def _make_analysis(self, when, score=0.5):
        conversation = Conversation.objects.create(title='t')
        analysis = ConversationAnalysis.objects.create(
            conversation=conversation,
            clarity_score=0.5, relevance_score=0.5, accuracy_score=0.5,
            completeness_score=0.5, sentiment='neutral', sentiment_score=0.0,
            empathy_score=0.5, avg_response_time=5.0, resolution=True,
            escalation_needed=False, fallback_count=0, overall_score=score,
        )
        # auto_now_add stamps now() on create; override for time travel.
        ConversationAnalysis.objects.filter(id=analysis.id).update(created_at=when)
        return analysis

    def _fixture(self):
        base = datetime(2026, 11, 20, 12, 0, tzinfo=dt_timezone.utc)
        for days, score in ((0, 0.4), (5, 0.6), (6, 0.8)):
            self._make_analysis(base + timedelta(days=days), score)

    def _ids(self, query):
        response = self.client.get('/api/reports/' + query)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        return [row['overall_score'] for row in response.data['results']]

    def test_after_excludes_older_analyses(self):
        self._fixture()
        self.assertEqual(self._ids('?analyzed_after=2026-11-25'), [0.8, 0.6])

    def test_before_includes_the_whole_named_day(self):
        self._fixture()
        self.assertEqual(self._ids('?analyzed_before=2026-11-25'), [0.6, 0.4])

    def test_exact_datetime_bounds_are_inclusive(self):
        self._fixture()
        self.assertEqual(
            self._ids('?analyzed_after=2026-11-25T12:00:00Z'), [0.8, 0.6])
        self.assertEqual(
            self._ids('?analyzed_before=2026-11-25T12:00:00Z'), [0.6, 0.4])

    def test_date_window_combines_both_ends(self):
        self._fixture()
        self.assertEqual(
            self._ids('?analyzed_after=2026-11-21&analyzed_before=2026-11-26'),
            [0.8, 0.6])

    def test_inverted_window_is_a_bad_request(self):
        self._fixture()
        response = self.client.get(
            '/api/reports/?analyzed_after=2026-11-26&analyzed_before=2026-11-25')
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_invalid_values_are_bad_requests(self):
        self._fixture()
        for query in ('?analyzed_after=banana', '?analyzed_before=25-11-2026'):
            response = self.client.get('/api/reports/' + query)
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_window_applies_to_summary_and_export(self):
        self._fixture()
        summary = self.client.get('/api/reports/summary/?analyzed_after=2026-11-26')
        self.assertEqual(summary.status_code, status.HTTP_200_OK)
        self.assertEqual(summary.data['total_analyses'], 1)
        export = self.client.get('/api/reports/export/?analyzed_before=2026-11-20')
        self.assertEqual(export.status_code, status.HTTP_200_OK)
        rows = export.content.decode().strip().splitlines()
        self.assertEqual(len(rows), 2)  # header + one data row

    def test_trends_respects_the_date_window(self):
        now = timezone.now()
        self._make_analysis(now, score=0.9)
        self._make_analysis(now - timedelta(days=10), score=0.1)
        cutoff = (now - timedelta(days=5)).date().isoformat()
        response = self.client.get(
            f'/api/reports/trends/?days=30&analyzed_before={cutoff}')
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        daily = response.data['daily']
        self.assertEqual(len(daily), 1)
        self.assertAlmostEqual(daily[0]['average_overall_score'], 0.1)
